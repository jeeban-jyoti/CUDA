// helper_functions.h
//
// Minimal stand-in for the CUDA Samples header of the same name
// (cuda-samples/Common/helper_functions.h + helper_string.h).
//
// Only the pieces used by this project are provided:
//   - checkCmdLineFlag(argc, argv, "name")        -> true if --name / -name is present
//   - getCmdLineArgumentInt(argc, argv, "name")   -> integer value of --name=V or --name V
//   - getCmdLineArgumentFloat / getCmdLineArgumentString (for convenience)
//
// It also pulls in the standard headers the samples header used to drag in
// (e.g. <iostream>), because several sources rely on that transitively.
//
// If you have the real CUDA Samples installed, you can use that header
// instead: it has the same function names and argument formats.

#ifndef BTP_HELPER_FUNCTIONS_H
#define BTP_HELPER_FUNCTIONS_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace btp_helper_detail {

// Strips leading '-' characters. Returns pointer into the same string.
inline const char *strip_dashes(const char *s) {
  while (*s == '-') ++s;
  return s;
}

// If argv[i] names the flag `ref` (as --ref, -ref, --ref=value), returns
// true and sets *value_out to the text after '=' (or nullptr if no '=').
inline bool match_flag(const char *arg, const char *ref, const char **value_out) {
  if (arg == nullptr || arg[0] != '-') return false;
  const char *name = strip_dashes(arg);
  size_t len = std::strlen(ref);
  if (std::strncmp(name, ref, len) != 0) return false;
  if (name[len] == '\0') {
    *value_out = nullptr;
    return true;
  }
  if (name[len] == '=') {
    *value_out = name + len + 1;
    return true;
  }
  return false;
}

// Finds the value text for flag `ref`. Accepts both "--ref=V" and "--ref V".
inline const char *find_value(int argc, const char **argv, const char *ref) {
  for (int i = 1; i < argc; ++i) {
    const char *val = nullptr;
    if (match_flag(argv[i], ref, &val)) {
      if (val != nullptr) return val;
      if (i + 1 < argc && argv[i + 1][0] != '-') return argv[i + 1];
      // Allow negative numbers as separate tokens, e.g. "--x -3".
      if (i + 1 < argc && argv[i + 1][0] == '-' && argv[i + 1][1] >= '0' &&
          argv[i + 1][1] <= '9')
        return argv[i + 1];
      return nullptr;
    }
  }
  return nullptr;
}

}  // namespace btp_helper_detail

// True if the flag (e.g. "help" for --help) appears on the command line.
inline bool checkCmdLineFlag(const int argc, const char **argv,
                             const char *string_ref) {
  for (int i = 1; i < argc; ++i) {
    const char *val = nullptr;
    if (btp_helper_detail::match_flag(argv[i], string_ref, &val)) return true;
  }
  return false;
}

// Integer value of --name=V (or --name V). Returns 0 if absent or invalid,
// matching the CUDA Samples behaviour.
inline int getCmdLineArgumentInt(const int argc, const char **argv,
                                 const char *string_ref) {
  const char *v = btp_helper_detail::find_value(argc, argv, string_ref);
  if (v == nullptr) return 0;
  return std::atoi(v);
}

inline float getCmdLineArgumentFloat(const int argc, const char **argv,
                                     const char *string_ref) {
  const char *v = btp_helper_detail::find_value(argc, argv, string_ref);
  if (v == nullptr) return 0.0f;
  return static_cast<float>(std::atof(v));
}

inline bool getCmdLineArgumentString(const int argc, const char **argv,
                                     const char *string_ref,
                                     char **string_retval) {
  const char *v = btp_helper_detail::find_value(argc, argv, string_ref);
  if (v == nullptr) return false;
  *string_retval = const_cast<char *>(v);
  return true;
}

#endif  // BTP_HELPER_FUNCTIONS_H
