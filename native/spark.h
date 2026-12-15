#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int32_t spark_start(void);
int32_t spark_push(uint64_t id);
int32_t spark_pop(void);
int32_t spark_step_push(uint64_t step);
int32_t spark_step_pop(void);
int32_t spark_stop(void);
#ifdef __cplusplus
}
#endif
