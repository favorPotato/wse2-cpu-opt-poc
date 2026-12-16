#pragma once
#include <x86intrin.h>

inline void _ReadWriteBarrier() {
    __asm__ volatile("" ::: "memory");
}
