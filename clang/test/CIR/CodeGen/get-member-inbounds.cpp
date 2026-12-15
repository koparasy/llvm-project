// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-cir %s -o %t-wrapv.cir
// RUN: FileCheck --check-prefix=WRAPV-CIR --input-file=%t-wrapv.cir %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-llvm %s -o %t-wrapv-cir.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv-cir.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -emit-llvm %s -o %t-wrapv.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv.ll %s

// Member accesses are inbounds nuw, except under -fwrapv-pointer or on a
// constant null base.

struct S {
  int a;
  int b;
};

int *field(S *s) { return &s->b; }

// CIR-LABEL: cir.func {{.*}} @_Z5fieldP1S(
// CIR:         cir.get_member inbounds nuw %{{.*}}[1] {name = "b"}
// WRAPV-CIR-LABEL: cir.func {{.*}} @_Z5fieldP1S(
// WRAPV-CIR:         cir.get_member %{{.*}}[1] {name = "b"}

// LLVM-LABEL: define {{.*}} ptr @_Z5fieldP1S(
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 4
// WRAPV-LLVM-LABEL: define {{.*}} ptr @_Z5fieldP1S(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i64 4

struct BF {
  int a;
  int x : 3;
  int y : 5;
};

void bitfield(BF *p) { p->y = 1; }

// CIR-LABEL: cir.func {{.*}} @_Z8bitfieldP2BF(
// CIR:         cir.get_member inbounds nuw %{{.*}}[1] {name = "y"}
// WRAPV-CIR-LABEL: cir.func {{.*}} @_Z8bitfieldP2BF(
// WRAPV-CIR:         cir.get_member %{{.*}}[1] {name = "y"}

// LLVM-LABEL: define {{.*}} void @_Z8bitfieldP2BF(
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 4
// WRAPV-LLVM-LABEL: define {{.*}} void @_Z8bitfieldP2BF(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i64 4

// A constant null base (old-style offsetof idiom) does not get inbounds.
int *null_base() { return &((S *)0)->b; }

// CIR-LABEL: cir.func {{.*}} @_Z9null_basev(
// CIR:         %[[NULL:.*]] = cir.const #cir.ptr<null> : !cir.ptr<!rec_S>
// CIR:         cir.get_member %[[NULL]][1] {name = "b"}

// LLVM-LABEL: define {{.*}} ptr @_Z9null_basev(
// LLVM:         ret ptr inttoptr (i64 4 to ptr)

// A reference member is bound through its storage address, which follows
// -fwrapv-pointer; a non-reference member initializer stays inbounds nuw.
struct R {
  int a;
  int &r;
  R(int &v) : a(0), r(v) {}
};

void ref_field(int &v) { R r(v); }

// CIR-LABEL: cir.func {{.*}} @_ZN1RC2ERi(
// CIR:         cir.get_member inbounds nuw %{{.*}}[0] {name = "a"}
// CIR:         cir.get_member inbounds nuw %{{.*}}[1] {name = "r"}
// WRAPV-CIR-LABEL: cir.func {{.*}} @_ZN1RC2ERi(
// WRAPV-CIR:         cir.get_member inbounds nuw %{{.*}}[0] {name = "a"}
// WRAPV-CIR:         cir.get_member %{{.*}}[1] {name = "r"}

// LLVM-LABEL: define {{.*}} void @_ZN1RC2ERi(
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 0
// LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 8
// WRAPV-LLVM-LABEL: define {{.*}} void @_ZN1RC2ERi(
// WRAPV-LLVM:         getelementptr inbounds nuw i8, ptr %{{.*}}, i64 0
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i64 8
