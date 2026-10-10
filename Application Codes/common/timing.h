// timing.h
//
// Wall-clock timing helper in the style of the Rodinia benchmark suite,
// which the pathfinder sources come from. It is only included when the
// sources are compiled with -DTIMING.
//
// Provides:
//   - <sys/time.h> (struct timeval, gettimeofday)
//   - tvsub(x, y, out): out = x - y, normalised so 0 <= tv_usec < 1e6
//
// Typical use (as in pathfinder*.cu):
//   gettimeofday(&start, NULL);
//   ... work ...
//   gettimeofday(&end, NULL);
//   tvsub(&end, &start, &tv);
//   ms += tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;

#ifndef BTP_TIMING_H
#define BTP_TIMING_H

#include <sys/time.h>

// out = x - y
static inline void tvsub(struct timeval *x, struct timeval *y,
                         struct timeval *out) {
  out->tv_sec = x->tv_sec - y->tv_sec;
  out->tv_usec = x->tv_usec - y->tv_usec;
  if (out->tv_usec < 0) {
    out->tv_sec--;
    out->tv_usec += 1000000;
  }
}

#endif  // BTP_TIMING_H
