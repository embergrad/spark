#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int32_t spark_start(void);
// Register 1..1024 UTF-8 bytes before or during a session. Returns zero on error.
uint64_t spark_register_name(const char* label, uint64_t length);
int32_t spark_push(uint64_t id);
int32_t spark_pop(void);
int32_t spark_step_push(uint64_t step);
int32_t spark_step_pop(void);
int32_t spark_stop(void);
#ifdef __cplusplus
}
#endif
