@echo off

setlocal

set DEFAULT_PRECISION=float
set LOCAL_THREADS=512
set LOCAL_SIZE=512

if not "%1"=="" (set NTYPE=%1) ELSE (set NTYPE=%DEFAULT_PRECISION%)

goto %NTYPE%
:int
:int32_t
:int16_t
:int8_t

set QUANTIZE=-DQUANTIZE_OPS

:float
:float32_t
:float16_t
:bf16_t
:bfloat16_t
:float8_t

if %NTYPE%==float set QUANT_SIZE=32
if %NTYPE%==float32_t set QUANT_SIZE=32
if %NTYPE%==float16_t set QUANT_SIZE=16
if %NTYPE%==bf16_t set QUANT_SIZE=16
if %NTYPE%==bfloat16_t set QUANT_SIZE=16
if %NTYPE%==float8_t set QUANT_SIZE=8
if %NTYPE%==int8_t set QUANT_SIZE=8
if %NTYPE%==int16_t set QUANT_SIZE=16
if %NTYPE%==int32_t set QUANT_SIZE=32
if %NTYPE%==int set QUANT_SIZE=32

if defined QUANTIZE (
echo Vector precision = %NTYPE%, WORKGROUPSIZE = %LOCAL_THREADS%, QUANT_SIZE = %QUANT_SIZE% %QUANTIZE%
) else (
echo Vector precision = %NTYPE%, WORKGROUPSIZE = %LOCAL_THREADS%, SIZE = %QUANT_SIZE%
)

if not exist spv md spv

for %%i in (*.comp) do glslc -O --target-env=vulkan1.4 -x glsl %%i -Dnfloat=%NTYPE% %QUANTIZE% -DQUANT_SIZE=%QUANT_SIZE% -DLOCAL_SIZE=%LOCAL_SIZE% -DLOCAL_THREADS=%LOCAL_THREADS% -o spv\%%i.%NTYPE%.spv
rem for %%i in (*.comp) do glslang -V %%i -Dnfloat=%NTYPE% %QUANTIZE% -DQUANT_SIZE=%QUANT_SIZE% -DLOCAL_SIZE=%LOCAL_SIZE% -DLOCAL_THREADS=%LOCAL_THREADS% -o spv\%%i.%NTYPE%.spv

endlocal