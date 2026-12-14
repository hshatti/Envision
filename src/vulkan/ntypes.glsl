
#extension GL_EXT_bfloat16 : enable
//#extension VK_KHR_shader_bfloat16 : enable

#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_8bit_storage : enable

#extension GL_EXT_control_flow_attributes : enable    // { enable (noinline, noreturn, nothrow) qualifiers, unroll }
//#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
//#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
//#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
//#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
//#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types : enable

// to support setting local_size from the program through constant_id
//#extension GL_KHR_vulkan_glsl : enable

//precision mediump float;
//precision highp float;
//precision lowp float;

/*
layout(constant_id = 0) const uint LOCAL_THD_X = LOCAL_THREADS;
layout(constant_id = 1) const uint LOCAL_THD_Y = 1;
layout(constant_id = 2) const uint LOCAL_THD_Z = 1;

layout (
	local_size_x = LOCAL_THD_X
      , local_size_y = LOCAL_THD_Y
      , local_size_z = LOCAL_THD_Z) in;
*/


/* layout (
	local_size_x = 16
      , local_size_y = 16
      , local_size_z = 1) in;
*/


#define EPSILON  0.000001
#define INF      1.0/0.0