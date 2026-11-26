; RUN: not llvm-as < %s -disable-output 2>&1 | FileCheck %s

declare {<4 x i32>, i32} @llvm.vp.load.ff.v4i32.p0(ptr, <4 x i1>, i32, ...)

define internal i64 @good_oracle(ptr %p, i64 %n) memory(argmem: read) nounwind nosync willreturn "oracle-function" {
  ret i64 %n
}
define internal i64 @oracle_i32_param(i32 %n) memory(argmem: read) nounwind nosync willreturn "oracle-function" {
  ret i64 0
}
define internal i64 @oracle_missing_attr(ptr %p, i64 %n) memory(argmem: read) nounwind nosync willreturn {
  ret i64 %n
}

define {<4 x i32>, i32} @test_direct_form(ptr %ptr, <4 x i1> %mask, i32 %evl) {
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_oracle_form(ptr %ptr, <4 x i1> %mask, i32 %evl, i64 %n) {
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @good_oracle, ptr %ptr, i64 %n)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_oracle_too_few_args(ptr %ptr, <4 x i1> %mask, i32 %evl) {
; CHECK: llvm.vp.load.ff oracle function argument count mismatch
; CHECK-NEXT: call { <4 x i32>, i32 } (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @good_oracle)
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @good_oracle)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_oracle_too_many_args(ptr %ptr, <4 x i1> %mask, i32 %evl, i64 %n) {
; CHECK: llvm.vp.load.ff oracle function argument count mismatch
; CHECK-NEXT: call { <4 x i32>, i32 } (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @good_oracle, ptr %ptr, i64 %n, i64 %n)
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @good_oracle, ptr %ptr, i64 %n, i64 %n)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_oracle_arg_type_mismatch(ptr %ptr, <4 x i1> %mask, i32 %evl) {
; CHECK: llvm.vp.load.ff oracle function argument type mismatch
; CHECK-NEXT: call { <4 x i32>, i32 } (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @oracle_i32_param, i64 42)
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @oracle_i32_param, i64 42)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_non_function_oracle(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr %not_fn) {
; CHECK: llvm.vp.load.ff fourth argument must be a direct reference to an oracle function
; CHECK-NEXT: call { <4 x i32>, i32 } (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr %not_fn)
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr %not_fn)
  ret {<4 x i32>, i32} %res
}

define {<4 x i32>, i32} @test_oracle_missing_attr(ptr %ptr, <4 x i1> %mask, i32 %evl, i64 %n) {
; CHECK: llvm.vp.load.ff oracle function must have the "oracle-function" attribute
; CHECK-NEXT: call { <4 x i32>, i32 } (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @oracle_missing_attr, ptr %ptr, i64 %n)
  %res = call {<4 x i32>, i32} (ptr, <4 x i1>, i32, ...) @llvm.vp.load.ff.v4i32.p0(ptr %ptr, <4 x i1> %mask, i32 %evl, ptr @oracle_missing_attr, ptr %ptr, i64 %n)
  ret {<4 x i32>, i32} %res
}
