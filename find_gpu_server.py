#!/usr/bin/env python3
"""
find_gpu_server.py: find the lab GPU server after its IP address changed.

Run it on your Mac while the Mac is on the lab network (or the lab VPN):

    cd ~/Desktop/Study/"BTP Cuda"
    python3 find_gpu_server.py                 # 10.10.68.1-254, about 10 seconds
    python3 find_gpu_server.py 10.10.x.x       # all of 10.10.0.0-10.10.255.255, about 6 minutes

(Write "x" or a quoted "*" for "any number": zsh, the Mac's shell, refuses a bare 10.10.*.*)

What it does, for every address in the range
  1. Port check: one plain TCP connect to port 22 (SSH), with a 1 s timeout and at
     most 200 connects in flight. Machines that answer are SSH servers, and their
     greeting line (for example "OpenSSH_9.6p1 Ubuntu-3ubuntu13.5") is kept.
  2. Host key: for each SSH server, ssh-keyscan fetches its public host key. A
     server keeps its host key when only its IP changes, so the script compares it
     with the key your Mac saved in ~/.ssh/known_hosts when you logged in to
     10.10.68.102 before. A match is your server, with certainty.
  3. Login check: a normal "ssh jeevan@HOST exit" with BatchMode=yes, which forbids
     ssh from asking you anything. When the server says it wants a password, ssh
     stops right there and the script writes down "asked for password: yes".

What it never does
  - It never types or sends a password. BatchMode=yes, PasswordAuthentication=no and
    KbdInteractiveAuthentication=no all keep ssh from sending one; the only login
    detail that goes out is the user name "jeevan".
  - It does not offer your SSH keys to these machines (PubkeyAuthentication=no).
  - It does not save the scanned machines in ~/.ssh/known_hosts, and it ignores
    ~/.ssh/config, so your normal ssh setup stays as it was.

Good to know: an SSH server answers the same way for a user name that does not exist
(on purpose, so that names can't be guessed). So "asked for password" means "this
machine takes password logins", not "jeevan has an account here". The host-key
match is what tells you which machine is yours.

Needs only Python 3.8+ and the ssh tools that come with macOS. The results are printed
as a table and saved to gpu_server_scan.csv next to this script.
"""

import argparse
import base64
import collections
import concurrent.futures as cf
import csv
import errno
import hashlib
import ipaddress
import itertools
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

DEFAULT_RANGE = "10.10.68.*"   # the old server's /24: fast, and the most likely place
OLD_IP = "10.10.68.102"        # where the server used to be
USER = "jeevan"                # your account on the server

TTY = sys.stdout.isatty()


def say(msg=""):
    """Print a normal line (and wipe the progress line first on a terminal)."""
    if TTY:
        sys.stdout.write("\r\033[K")
    print(msg, flush=True)


def status(msg):
    """Overwrite a one-line progress message (terminal only)."""
    if TTY:
        sys.stdout.write("\r\033[K" + msg)
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# 1. Which addresses to try
# ---------------------------------------------------------------------------
def expand_targets(specs):
    """Turn '10.10.68.*', '10.10.x.x', '10.10.60-70.*', '10.10.68.0/24' or a single
    address into a list of IP strings (duplicates dropped, order kept).
    A wildcard in the last place means 1-254, so .0 and .255 are skipped."""
    seen, out = set(), []
    for spec in specs:
        spec = spec.strip()
        if "/" in spec:
            net = ipaddress.ip_network(spec, strict=False)
            addrs = (str(a) for a in (net.hosts() if net.num_addresses > 2 else net))
        else:
            parts = spec.split(".")
            if len(parts) != 4:
                raise ValueError("not an IPv4 address or range: %r" % spec)
            octets = []
            for i, p in enumerate(parts):
                if p in ("*", "x", "X"):
                    lo, hi = (1, 254) if i == 3 else (0, 255)
                elif "-" in p:
                    lo, hi = (int(v) for v in p.split("-", 1))
                else:
                    lo = hi = int(p)
                if not 0 <= lo <= hi <= 255:
                    raise ValueError("bad number %r in %r" % (p, spec))
                octets.append(range(lo, hi + 1))
            addrs = (".".join(map(str, t)) for t in itertools.product(*octets))
        for a in addrs:
            if a not in seen:
                seen.add(a)
                out.append(a)
    return out


def local_address_toward(ip):
    """The Mac's own address on the route to `ip`, or None if there is no route.
    (A UDP 'connect' only picks a route; it sends no packet.)"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((ip, 22))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def raise_open_file_limit(want):
    """macOS allows only 256 open files per program by default, which is too few for
    200 connects in flight. Raise the soft limit for this run only."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        return resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Port 22 check (plain TCP connect, nothing else)
# ---------------------------------------------------------------------------
UNREACHABLE = {errno.EHOSTUNREACH, errno.ENETUNREACH, getattr(errno, "EHOSTDOWN", -1)}
TOO_MANY_FILES = {errno.EMFILE, errno.ENFILE}


def read_greeting(sock):
    """An SSH server speaks first, with one line like 'SSH-2.0-OpenSSH_9.6p1 Ubuntu-3'."""
    try:
        sock.settimeout(3.0)
        data = sock.recv(256)
    except OSError:
        return ""
    return data.split(b"\n", 1)[0].decode("ascii", "replace").strip()


def tcp_probe(ip, port, timeout):
    """One TCP connect to ip:port. Returns (state, greeting), where state is
    'open', 'closed' (refused), 'unreachable' (no route) or 'silent' (no answer)."""
    for _ in range(20):                      # only repeats on "too many open files"
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except OSError as e:
            if e.errno in TOO_MANY_FILES:
                time.sleep(0.2)
                continue
            raise
        s.settimeout(timeout)
        try:
            rc = s.connect_ex((ip, port))
            if rc == 0:
                return "open", read_greeting(s)
            if rc == errno.ECONNREFUSED:
                return "closed", ""
            if rc in UNREACHABLE:
                return "unreachable", ""
            if rc in TOO_MANY_FILES:
                time.sleep(0.2)
                continue
            return "silent", ""
        except socket.timeout:
            return "silent", ""
        except OSError as e:
            if e.errno in TOO_MANY_FILES:
                time.sleep(0.2)
                continue
            if e.errno == errno.ECONNREFUSED:
                return "closed", ""
            if e.errno in UNREACHABLE:
                return "unreachable", ""
            return "silent", ""
        finally:
            s.close()
    return "silent", ""


def short_greeting(greeting):
    return greeting[len("SSH-2.0-"):] if greeting.startswith("SSH-2.0-") else greeting


def port_scan(targets, port, timeout, workers):
    """Connect to port 22 on every target with a capped thread pool.
    Ctrl-C stops the scan early and keeps what was found so far."""
    found = {}                               # ip -> greeting line
    counts = collections.Counter()
    t0 = last = time.time()
    pool = cf.ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(tcp_probe, ip, port, timeout): ip for ip in targets}
    interrupted = False
    try:
        for fut in cf.as_completed(futures):
            ip = futures[fut]
            state, greeting = fut.result()
            counts[state] += 1
            if state == "open":
                found[ip] = greeting
                say("  port %d open: %-15s %s" % (port, ip, short_greeting(greeting)))
            now = time.time()
            if now - last > 0.5:
                last = now
                done = sum(counts.values())
                status("  checked %d/%d addresses, %d with SSH, %.0f s"
                       % (done, len(targets), len(found), now - t0))
    except KeyboardInterrupt:
        interrupted = True
        for fut in futures:
            fut.cancel()
        say("\nStopped with Ctrl-C. Carrying on with the %d SSH machines found so far." % len(found))
    pool.shutdown(wait=not interrupted)
    say("  checked %d addresses in %.0f s: %d with port %d open"
        % (sum(counts.values()), time.time() - t0, len(found), port))
    return found, counts, interrupted


# ---------------------------------------------------------------------------
# 3. Host keys: what the server shows vs what your Mac saved before
# ---------------------------------------------------------------------------
def fingerprint(blob_b64):
    """The SHA256 fingerprint ssh prints, e.g. 'SHA256:4b3w...', for a base64 key."""
    raw = base64.b64decode(blob_b64 + "=" * (-len(blob_b64) % 4), validate=True)
    return "SHA256:" + base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")


def saved_fingerprints(host, port, known_hosts):
    """Fingerprints of the host keys saved in known_hosts for `host`. Uses
    'ssh-keygen -F', which also finds entries in a hashed known_hosts file."""
    if not os.path.isfile(known_hosts):
        return {}
    name = host if port == 22 else "[%s]:%d" % (host, port)
    try:
        out = subprocess.run(["ssh-keygen", "-F", name, "-f", known_hosts],
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    saved = {}
    for line in out.splitlines():
        t = line.split()
        if not t or t[0].startswith("#") or t[0] in ("@revoked", "@cert-authority"):
            continue
        if len(t) >= 3:
            try:
                saved[fingerprint(t[2])] = t[1]          # fingerprint -> key type
            except ValueError:
                pass
    return saved


def scan_host_keys(ip, port, timeout):
    """[(key type, fingerprint)] the machine offers, via ssh-keyscan (public keys only)."""
    cmd = ["ssh-keyscan", "-T", str(max(1, int(round(timeout)))), "-p", str(port),
           "-t", "ed25519,ecdsa,rsa", ip]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout * 3 + 10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    keys = []
    for line in out.splitlines():
        t = line.split()
        if len(t) >= 3 and not t[0].startswith("#"):
            try:
                keys.append((t[1], fingerprint(t[2])))
            except ValueError:
                pass
    return keys


# ---------------------------------------------------------------------------
# 4. Login check: does "ssh jeevan@HOST" get to the password question?
# ---------------------------------------------------------------------------
SSH_PROBE_OPTIONS = [
    "-F", "none",                           # ignore ~/.ssh/config: every machine is tried the same way
    "-o", "BatchMode=yes",                  # never prompt for anything, so no password can be typed
    "-o", "PasswordAuthentication=no",      # ...and don't send one either
    "-o", "KbdInteractiveAuthentication=no",
    "-o", "PubkeyAuthentication=no",        # don't offer your SSH keys to unknown machines
    "-o", "GSSAPIAuthentication=no",
    "-o", "StrictHostKeyChecking=no",       # unknown machine: carry on to the login step...
    "-o", "UserKnownHostsFile=/dev/null",   # ...without saving its key in your known_hosts
    "-o", "GlobalKnownHostsFile=/dev/null",
    "-o", "ConnectionAttempts=1",
]


def login_check(ip, user, port, timeout):
    """Run 'ssh user@ip exit' with the options above. The server replies with the
    login methods it would accept, e.g. 'Permission denied (publickey,password)',
    and ssh stops there because it is not allowed to ask you for the password."""
    cmd = (["ssh"] + SSH_PROBE_OPTIONS +
           ["-o", "ConnectTimeout=%d" % max(1, int(round(timeout))),
            "-p", str(port), "-l", user, ip, "exit"])
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=timeout * 3 + 15)
    except subprocess.TimeoutExpired:
        return {"asked": "?", "methods": "", "note": "ssh did not finish in time"}
    except OSError as e:
        return {"asked": "?", "methods": "", "note": "could not run ssh: %s" % e}
    lines = [l.strip() for l in p.stderr.splitlines()
             if l.strip() and not l.startswith("Warning: Permanently added")]
    if p.returncode == 0:
        return {"asked": "no", "methods": "none", "note": "let %s in with no password" % user}
    m = re.search(r"Permission denied \(([^)]*)\)", p.stderr)
    if m:
        methods = m.group(1)
        wants_password = bool({"password", "keyboard-interactive"} & set(methods.split(",")))
        # anything else on stderr is the server's own login banner (often names the machine)
        banner = " / ".join(l for l in lines if "Permission denied" not in l)
        return {"asked": "yes" if wants_password else "no", "methods": methods,
                "note": banner[:80]}
    reason = lines[-1] if lines else "ssh exit code %d" % p.returncode
    reason = re.sub(r"^ssh: connect to host \S+ port \d+: ", "", reason)
    return {"asked": "?", "methods": "", "note": reason[:80]}


def reverse_dns(ips, timeout=3.0):
    """Host names for the SSH machines, if the lab's DNS has them. Daemon threads with a
    deadline, so a slow DNS server can't hold the script up."""
    names = {}

    def work(ip):
        try:
            names[ip] = socket.gethostbyaddr(ip)[0]
        except Exception:
            names[ip] = ""

    ips = list(ips)
    for i in range(0, len(ips), 32):
        batch = [threading.Thread(target=work, args=(ip,), daemon=True) for ip in ips[i:i + 32]]
        for t in batch:
            t.start()
        deadline = time.time() + timeout
        for t in batch:
            t.join(max(0.0, deadline - time.time()))
    return {ip: names.get(ip, "") for ip in ips}


def check_ssh_host(ip, greeting, args, wanted):
    keys = scan_host_keys(ip, args.port, args.ssh_timeout)
    fps = {fp for _, fp in keys}
    matched = sorted(fps & set(wanted))
    order = {"ssh-ed25519": 0, "ecdsa-sha2-nistp256": 1, "ssh-rsa": 2}
    shown = matched[0] if matched else (
        sorted(keys, key=lambda k: order.get(k[0], 9))[0][1] if keys else "")
    if args.no_login_check:
        login = {"asked": "-", "methods": "", "note": "login check skipped"}
    else:
        login = login_check(ip, args.user, args.port, args.ssh_timeout)
    return {
        "ip": ip,
        "key_match": "YES" if matched else ("no" if keys else "no key read"),
        "asked_for_password": login["asked"],
        "login_methods": login["methods"],
        "ssh_software": short_greeting(greeting),
        "host_name": "",
        "fingerprint": shown,
        "all_fingerprints": " ".join("%s=%s" % k for k in keys),
        "note": login["note"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="Find the lab GPU server by its saved SSH host key, without sending a password.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  python3 find_gpu_server.py                 # 10.10.68.1-254 (default)\n"
               "  python3 find_gpu_server.py 10.10.x.x       # all of 10.10.*.*\n"
               "  python3 find_gpu_server.py 10.10.60-75.x   # 16 subnets around the old one\n")
    ap.add_argument("ranges", nargs="*", default=[DEFAULT_RANGE],
                    help="addresses to try: 10.10.68.x, 10.10.x.x, 10.10.60-75.x, "
                         "10.10.68.0/24 or single IPs (default %s)" % DEFAULT_RANGE)
    ap.add_argument("--user", default=USER, help="user name for the login check (default %s)" % USER)
    ap.add_argument("--old-ip", default=OLD_IP,
                    help="the server's old address; its saved host key is what we look for "
                         "(default %s)" % OLD_IP)
    ap.add_argument("--fingerprint", action="append", default=[], metavar="SHA256:...",
                    help="also look for this host-key fingerprint (can repeat)")
    ap.add_argument("--known-hosts", default="~/.ssh/known_hosts",
                    help="where your Mac saved host keys (default ~/.ssh/known_hosts)")
    ap.add_argument("--port", type=int, default=22, help="SSH port (default 22)")
    ap.add_argument("--timeout", type=float, default=1.0,
                    help="seconds to wait for each TCP connect (default 1)")
    ap.add_argument("--workers", type=int, default=200,
                    help="TCP connects in flight at once (default 200)")
    ap.add_argument("--ssh-workers", type=int, default=12,
                    help="SSH machines checked at once in steps 2-3 (default 12)")
    ap.add_argument("--ssh-timeout", type=float, default=5.0,
                    help="seconds ssh / ssh-keyscan wait for a machine (default 5)")
    ap.add_argument("--no-login-check", action="store_true",
                    help="skip step 3 (the ssh %s@HOST check); only compare host keys" % USER)
    ap.add_argument("--csv", default=os.path.join(here, "gpu_server_scan.csv"),
                    help="where to save the results (default: gpu_server_scan.csv next to this script)")
    args = ap.parse_args()

    for tool in ("ssh", "ssh-keyscan", "ssh-keygen"):
        if not shutil.which(tool):
            sys.exit("This script needs '%s', which comes with macOS; it was not found on PATH." % tool)

    try:
        targets = expand_targets(args.ranges)
    except ValueError as e:
        sys.exit("Could not read the range: %s" % e)
    if not targets:
        sys.exit("The range is empty.")
    # Try the old server's /24 first, so the most likely hits show up early.
    try:
        old_net = ipaddress.ip_network(args.old_ip + "/24", strict=False)
        targets.sort(key=lambda ip: ipaddress.ip_address(ip) not in old_net)
    except ValueError:
        pass

    limit = raise_open_file_limit(args.workers + 128)
    if limit is not None and args.workers > limit - 64:
        args.workers = max(16, limit - 64)

    # --- what we are looking for -------------------------------------------
    known_hosts = os.path.expanduser(args.known_hosts)
    wanted = saved_fingerprints(args.old_ip, args.port, known_hosts)
    for fp in args.fingerprint:
        wanted[fp if fp.startswith("SHA256:") else "SHA256:" + fp] = "given"
    say("Looking for the server that used to be %s." % args.old_ip)
    if wanted:
        say("Saved host key(s) for %s in %s:" % (args.old_ip, args.known_hosts))
        for fp, kind in wanted.items():
            say("    %-20s %s" % (kind, fp))
    else:
        say("No host key for %s was found in %s, so the key comparison can't pin it down;"
            % (args.old_ip, args.known_hosts))
        say("the list of machines that ask %s for a password is the next best clue." % args.user)

    me = local_address_toward(targets[0])
    if me is None:
        say("\nThis Mac has no route to %s. Connect to the lab network or VPN first." % targets[0])
        sys.exit(1)
    say("This Mac's address on the way there: %s" % me)
    if not ipaddress.ip_address(me) in ipaddress.ip_network("10.0.0.0/8"):
        say("  (That is not a 10.x address. If you are off campus, connect to the lab VPN first.)")

    est = (len(targets) / float(args.workers)) * args.timeout
    say("\nStep 1/3: checking port %d on %d addresses (%d at a time, %.1f s timeout; "
        "up to ~%.0f s). Ctrl-C stops early."
        % (args.port, len(targets), args.workers, args.timeout, max(est, 1)))
    found, counts, interrupted = port_scan(targets, args.port, args.timeout, args.workers)

    if not found:
        say("\nNo machine in this range has port %d open." % args.port)
        scanned = sum(counts.values())
        if scanned and counts["unreachable"] > 0.5 * scanned:
            say("Most addresses said 'no route to host'. Two usual causes on a Mac:\n"
                "  - Off campus: connect to the lab VPN first.\n"
                "  - macOS 15 or later: allow your terminal app under System Settings >\n"
                "    Privacy & Security > Local Network, then run this again.")
        elif len(targets) <= 1024:
            say('Try the wider range:  python3 find_gpu_server.py 10.10.x.x')
        sys.exit(1)

    # --- steps 2 and 3 on every SSH machine --------------------------------
    say("\nStep 2/3 and 3/3: reading host keys and checking whether %d machines ask '%s' "
        "for a password (no password is sent)..." % (len(found), args.user))
    names = reverse_dns(found)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=args.ssh_workers) as pool:
        futs = [pool.submit(check_ssh_host, ip, g, args, wanted) for ip, g in found.items()]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            row = fut.result()
            row["host_name"] = names.get(row["ip"], "")
            rows.append(row)
            status("  %d/%d machines checked" % (i, len(futs)))
    say("")

    def rank(r):
        group = 0 if r["key_match"] == "YES" else (1 if r["asked_for_password"] == "yes" else 2)
        return (group, ipaddress.ip_address(r["ip"]))
    rows.sort(key=rank)

    # --- table ---------------------------------------------------------------
    def asked_text(r):
        if r["asked_for_password"] == "yes":
            return "yes"
        if r["asked_for_password"] == "no":
            return "no (%s)" % r["login_methods"] if r["login_methods"] else "no"
        return r["asked_for_password"]

    header = ("#", "IP", "SAME KEY AS OLD", "ASKED %s FOR PASSWORD" % args.user.upper(),
              "SSH SOFTWARE", "NAME / NOTE")
    table = [header]
    for i, r in enumerate(rows, 1):
        name = r["host_name"] or r["note"]
        if r["host_name"] and r["note"]:
            name += "  (%s)" % r["note"]
        table.append((str(i), r["ip"], r["key_match"], asked_text(r),
                      r["ssh_software"][:38], name[:60]))
    widths = [max(len(row[c]) for row in table) for c in range(len(header) - 1)]
    for j, row in enumerate(table):
        say("  " + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)) + "  " + row[-1])
        if j == 0:
            say("  " + "  ".join("-" * w for w in widths) + "  " + "-" * len(row[-1]))

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    say("\nSaved to %s" % args.csv)

    # --- verdict -------------------------------------------------------------
    matches = [r for r in rows if r["key_match"] == "YES"]
    asked = [r for r in rows if r["asked_for_password"] == "yes"]
    say("")
    if len(matches) == 1:
        r = matches[0]
        say("FOUND IT: %s has the same host key as %s, so it is your GPU server." % (r["ip"], args.old_ip))
        say("Log in with:   ssh %s@%s" % (args.user, r["ip"]))
        say("ssh will say it doesn't know this address yet. The fingerprint it shows should be")
        say("    %s" % r["fingerprint"])
        say("If it is, type 'yes', then your password as usual.")
    elif len(matches) > 1:
        say("%d machines have the old server's host key (cloned machines?): %s"
            % (len(matches), ", ".join(r["ip"] for r in matches)))
    elif wanted:
        say("No machine in this range has the old server's host key.")
        if len(targets) <= 1024:
            say("It may sit in another subnet. Try:   python3 find_gpu_server.py 10.10.x.x")
        say("If the server was reinstalled, its key changed too; then the machines that asked")
        say("%s for a password (%d of them above) are the candidates." % (args.user, len(asked)))
    else:
        say("%d machine(s) asked %s for a password: %s"
            % (len(asked), args.user, ", ".join(r["ip"] for r in asked) or "none"))
    if interrupted:
        say("(The port scan was stopped early, so this list may be incomplete.)")


if __name__ == "__main__":
    main()
