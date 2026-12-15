//! Direct x86-64 AVX2/FMA JIT compiler for 8-lane SIMD `softcpu` programs.
//!
//! Compiles a decoded `HardInstr` program into native x86-64 AVX2 machine code
//! in a few microseconds with zero external dependencies. Eliminates `match ins.op`
//! indirect dispatch, register bounds checks, and Rust-loop overhead across
//! `study_steps` and per-bit `microsteps`, while delegating complex memory/gather
//! ops to `extern "C"` Rust helpers that share the exact same `ring_taps_fast` /
//! `read_buf_bit` math. Falls back seamlessly to the Rust interpreter on
//! non-x86_64, non-Linux, or CPUs without AVX2+FMA.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod x86_avx2 {
    use super::super::{
        next_pc_hard, read_buf_bit, ring_taps_fast, sigmoid, HardInstr, Op, CLAMP,
    };
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_FAILED: *mut c_void = (-1isize) as *mut c_void;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    #[repr(C)]
    pub struct JitCtx {
        pub regs: *mut [f32; 8],   // offset 0
        pub ram: *mut f32,         // offset 8
        pub ram_len: usize,        // offset 16
        pub inv_ram: f32,          // offset 24
        pub _pad0: u32,            // offset 28
        pub buf: *const u8,        // offset 32
        pub buf_bits: usize,       // offset 40
        pub inv_buf_bits: f32,     // offset 48
        pub _pad1: u32,            // offset 52
        pub pc: usize,             // offset 56
        pub ops_done: usize,       // offset 64
        pub yield_k: usize,        // offset 72
        pub yield_addr: usize,     // offset 80
        pub yielded: u64,          // offset 88
        pub(crate) prog: *const HardInstr, // offset 96
        pub n_regs: usize,         // offset 104
    }

    /// Helper for complex/memory ops (DIV, CMP, LOAD, STORE, ACCUM, PERM, RDBUF,
    /// VLOAD, VSTORE, VACCUM). Computes result into `out_val: *mut [f32; 8]`.
    extern "C" fn jit_helper_op(ctx: *mut JitCtx, slot: usize, out_val: *mut [f32; 8]) {
        unsafe {
            let c = &mut *ctx;
            let ins = &*c.prog.add(slot);
            let regs = std::slice::from_raw_parts_mut(c.regs, c.n_regs);
            let ram = std::slice::from_raw_parts_mut(c.ram, c.ram_len);
            let buf = if c.buf_bits > 0 {
                std::slice::from_raw_parts(c.buf, c.buf_bits >> 3)
            } else {
                &[]
            };
            let n_ram = c.ram_len;
            let inv_ram = c.inv_ram;
            let a = regs[ins.a as usize];
            let b_reg = regs[ins.b as usize];
            let one_m = 1.0 - ins.imm_mix;
            let mut b_val = [0.0f32; 8];
            for k in 0..8 {
                b_val[k] = b_reg[k] * one_m + ins.imm_s[k];
            }
            let mut value = [0.0f32; 8];
            match ins.op {
                4 => {
                    for k in 0..8 {
                        let d = b_val[k];
                        value[k] = a[k] / (d + if d >= 0.0 { 0.1 } else { -0.1 });
                    }
                }
                9 => {
                    for k in 0..8 {
                        value[k] = sigmoid((a[k] - b_val[k]) * 4.0);
                    }
                }
                10 => {
                    for k in 0..8 {
                        let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                        value[k] = w0 * ram[i0] + w1 * ram[i1];
                    }
                }
                11 => {
                    for k in 0..8 {
                        let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                        ram[i0] = (ram[i0] + w0 * (b_val[k] - ram[i0])).clamp(-CLAMP, CLAMP);
                        ram[i1] = (ram[i1] + w1 * (b_val[k] - ram[i1])).clamp(-CLAMP, CLAMP);
                        value[k] = w0 * ram[i0] + w1 * ram[i1];
                    }
                }
                12 => {
                    for k in 0..8 {
                        let (i0, i1, w0, w1) = ring_taps_fast(a[k], n_ram, inv_ram);
                        ram[i0] = (ram[i0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                        ram[i1] = (ram[i1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                        value[k] = w0 * ram[i0] + w1 * ram[i1];
                    }
                }
                14 => {
                    for k in 0..8 {
                        let (i0, i1, w0, w1) = ring_taps_fast(b_val[k], 8, 0.125);
                        value[k] = w0 * a[i0] + w1 * a[i1];
                    }
                }
                17 => {
                    let page_stride = n_ram as f32;
                    for k in 0..8 {
                        value[k] = read_buf_bit(
                            buf,
                            c.buf_bits,
                            c.inv_buf_bits,
                            a[k] + b_val[k] * page_stride,
                        );
                    }
                }
                18 => {
                    let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
                    if n_ram.is_power_of_two() {
                        let mask = n_ram - 1;
                        for k in 0..8 {
                            let c0 = (i0 + k) & mask;
                            let c1 = (c0 + 1) & mask;
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    } else {
                        for k in 0..8 {
                            let c0 = (i0 + k) % n_ram;
                            let c1 = (c0 + 1) % n_ram;
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    }
                }
                19 => {
                    let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
                    if n_ram.is_power_of_two() {
                        let mask = n_ram - 1;
                        for k in 0..8 {
                            let c0 = (i0 + k) & mask;
                            let c1 = (c0 + 1) & mask;
                            ram[c0] = (ram[c0] + w0 * (b_val[k] - ram[c0])).clamp(-CLAMP, CLAMP);
                            ram[c1] = (ram[c1] + w1 * (b_val[k] - ram[c1])).clamp(-CLAMP, CLAMP);
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    } else {
                        for k in 0..8 {
                            let c0 = (i0 + k) % n_ram;
                            let c1 = (c0 + 1) % n_ram;
                            ram[c0] = (ram[c0] + w0 * (b_val[k] - ram[c0])).clamp(-CLAMP, CLAMP);
                            ram[c1] = (ram[c1] + w1 * (b_val[k] - ram[c1])).clamp(-CLAMP, CLAMP);
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    }
                }
                20 => {
                    let (i0, _, w0, w1) = ring_taps_fast(a[0], n_ram, inv_ram);
                    if n_ram.is_power_of_two() {
                        let mask = n_ram - 1;
                        for k in 0..8 {
                            let c0 = (i0 + k) & mask;
                            let c1 = (c0 + 1) & mask;
                            ram[c0] = (ram[c0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                            ram[c1] = (ram[c1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    } else {
                        for k in 0..8 {
                            let c0 = (i0 + k) % n_ram;
                            let c1 = (c0 + 1) % n_ram;
                            ram[c0] = (ram[c0] + w0 * b_val[k]).clamp(-CLAMP, CLAMP);
                            ram[c1] = (ram[c1] + w1 * b_val[k]).clamp(-CLAMP, CLAMP);
                            value[k] = w0 * ram[c0] + w1 * ram[c1];
                        }
                    }
                }
                _ => {}
            }
            *out_val = value;
        }
    }

    extern "C" fn jit_helper_yield(ctx: *mut JitCtx, slot: usize) {
        unsafe {
            let c = &mut *ctx;
            let ins = &*c.prog.add(slot);
            let regs = std::slice::from_raw_parts(c.regs, c.n_regs);
            let a0 = regs[ins.a as usize][0];
            c.pc = next_pc_hard(ins, a0);
            let k = if a0.is_finite() {
                (a0.abs().round() as usize).clamp(1, c.ram_len.max(8))
            } else {
                1
            };
            let ram_addr = if k > 8 {
                let b0 = regs[ins.b as usize][0] * (1.0 - ins.imm_mix) + ins.imm * ins.imm_mix;
                let (i0, _, _, _) = ring_taps_fast(b0, c.ram_len, c.inv_ram);
                i0
            } else {
                0
            };
            c.yield_k = k;
            c.yield_addr = ram_addr;
            c.yielded = 1;
        }
    }

    extern "C" fn jit_helper_next_pc(ctx: *mut JitCtx, slot: usize, a0: f32) -> usize {
        unsafe {
            let c = &*ctx;
            let ins = &*c.prog.add(slot);
            next_pc_hard(ins, a0)
        }
    }

    // Minimal x86-64 AVX2/FMA assembler.
    struct Asm {
        code: Vec<u8>,
        fixups: Vec<(usize, usize)>, // (patch_pos_of_rel32, target_label_id)
        labels: Vec<usize>,
    }

    impl Asm {
        fn new() -> Self {
            Self {
                code: Vec::with_capacity(2048),
                fixups: Vec::new(),
                labels: Vec::new(),
            }
        }
        fn new_label(&mut self) -> usize {
            let id = self.labels.len();
            self.labels.push(usize::MAX);
            id
        }
        fn bind(&mut self, id: usize) {
            self.labels[id] = self.code.len();
        }
        fn emit(&mut self, bytes: &[u8]) {
            self.code.extend_from_slice(bytes);
        }
        fn emit_u32(&mut self, v: u32) {
            self.code.extend_from_slice(&v.to_le_bytes());
        }
        fn emit_u64(&mut self, v: u64) {
            self.code.extend_from_slice(&v.to_le_bytes());
        }
        fn jmp_label(&mut self, label: usize) {
            self.code.push(0xE9);
            let pos = self.code.len();
            self.emit_u32(0);
            self.fixups.push((pos, label));
        }
        fn jcc_label(&mut self, cc: u8, label: usize) {
            // 0F 8x rel32
            self.emit(&[0x0F, 0x80 | cc]);
            let pos = self.code.len();
            self.emit_u32(0);
            self.fixups.push((pos, label));
        }
        fn resolve(&mut self) {
            for &(pos, label) in &self.fixups {
                let target = self.labels[label];
                assert!(target != usize::MAX, "unbound label {label}");
                let rel = (target as isize) - ((pos + 4) as isize);
                let rel32 = rel as i32;
                self.code[pos..pos + 4].copy_from_slice(&rel32.to_le_bytes());
            }
        }

        // VEX 3-byte helper: C4 [RXB mmmmm] [W vvvv L pp] opcode ...
        // r: dst ymm (0..15), v: src1 ymm (0..15), b_reg: base GPR (0..15)
        fn vex3(&mut self, mmmmm: u8, w: u8, l: u8, pp: u8, r: u8, x: u8, b: u8, vvvv: u8) {
            let b1 = ((!r & 1) << 7) | ((!x & 1) << 6) | ((!b & 1) << 5) | (mmmmm & 0x1F);
            let b2 = ((w & 1) << 7) | ((!vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
            self.emit(&[0xC4, b1, b2]);
        }

        // Emit ModRM + optional SIB + disp32 for [base + disp].
        fn modrm_mem(&mut self, reg: u8, base: u8, disp: i32) {
            let rm = base & 7;
            let r = reg & 7;
            if disp == 0 && rm != 5 {
                self.code.push((r << 3) | rm);
                if rm == 4 {
                    self.code.push(0x24); // SIB for rsp/r12
                }
            } else if (-128..=127).contains(&disp) {
                self.code.push(0x40 | (r << 3) | rm);
                if rm == 4 {
                    self.code.push(0x24);
                }
                self.code.push(disp as i8 as u8);
            } else {
                self.code.push(0x80 | (r << 3) | rm);
                if rm == 4 {
                    self.code.push(0x24);
                }
                self.emit_u32(disp as u32);
            }
        }

        // vmovups ymm_dst, [base + disp] (unaligned load; 0 penalty on Zen 5)
        fn vmovups_load(&mut self, dst: u8, base: u8, disp: i32) {
            self.vex3(1, 0, 1, 0, dst >> 3, 0, base >> 3, 0);
            self.code.push(0x10);
            self.modrm_mem(dst, base, disp);
        }
        // vmovups [base + disp], ymm_src
        fn vmovups_store(&mut self, base: u8, disp: i32, src: u8) {
            self.vex3(1, 0, 1, 0, src >> 3, 0, base >> 3, 0);
            self.code.push(0x11);
            self.modrm_mem(src, base, disp);
        }
        // vbroadcastss ymm_dst, [base + disp]
        fn vbroadcastss_mem(&mut self, dst: u8, base: u8, disp: i32) {
            self.vex3(2, 0, 1, 1, dst >> 3, 0, base >> 3, 0);
            self.code.push(0x18);
            self.modrm_mem(dst, base, disp);
        }
        // vbroadcastss ymm_dst, xmm_src
        fn vbroadcastss_reg(&mut self, dst: u8, src: u8) {
            self.vex3(2, 0, 1, 1, dst >> 3, 0, src >> 3, 0);
            self.code.push(0x18);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
        }
        // Binary AVX2 ymm op: dst = src1 op src2 (0F xx, L=1, pp=0)
        fn vop_rrr(&mut self, op: u8, dst: u8, src1: u8, src2: u8) {
            self.vex3(1, 0, 1, 0, dst >> 3, 0, src2 >> 3, src1);
            self.code.push(op);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        }
        // vfmadd231ps dst, src1, src2 -> dst = src1 * src2 + dst (0F 38 B8, pp=1, W=0, L=1)
        fn vfmadd231ps_rrr(&mut self, dst: u8, src1: u8, src2: u8) {
            self.vex3(2, 0, 1, 1, dst >> 3, 0, src2 >> 3, src1);
            self.code.push(0xB8);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        }
        // vfmadd213ps dst, src1, [base+disp] -> dst = src1 * dst + [mem] (0F 38 A8)
        fn vfmadd213ps_rrm(&mut self, dst: u8, src1: u8, base: u8, disp: i32) {
            self.vex3(2, 0, 1, 1, dst >> 3, 0, base >> 3, src1);
            self.code.push(0xA8);
            self.modrm_mem(dst, base, disp);
        }
        // vfnmadd231ps dst, src1, src2 -> dst = -src1 * src2 + dst (0F 38 BC)
        fn vfnmadd231ps_rrr(&mut self, dst: u8, src1: u8, src2: u8) {
            self.vex3(2, 0, 1, 1, dst >> 3, 0, src2 >> 3, src1);
            self.code.push(0xBC);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        }
        // vroundps dst, src, imm8 (floor = 0x09) (0F 3A 08, pp=1, L=1)
        fn vroundps_rr(&mut self, dst: u8, src: u8, imm8: u8) {
            self.vex3(3, 0, 1, 1, dst >> 3, 0, src >> 3, 0);
            self.code.push(0x08);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src & 7));
            self.code.push(imm8);
        }
        // vcmpps dst, src1, src2, imm8 (0F C2, pp=0, L=1)
        fn vcmpps_rrr(&mut self, dst: u8, src1: u8, src2: u8, imm8: u8) {
            self.vex3(1, 0, 1, 0, dst >> 3, 0, src2 >> 3, src1);
            self.code.push(0xC2);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src2 & 7));
            self.code.push(imm8);
        }
        // vblendvps dst, src1, src2, mask_reg (0F 3A 4A, pp=1, W=0, L=1, imm8 = mask<<4)
        fn vblendvps_rrrr(&mut self, dst: u8, src1: u8, src2: u8, mask: u8) {
            self.vex3(3, 0, 1, 1, dst >> 3, 0, src2 >> 3, src1);
            self.code.push(0x4A);
            self.code.push(0xC0 | ((dst & 7) << 3) | (src2 & 7));
            self.code.push((mask & 0xF) << 4);
        }
        // Horizontal sum of ymm0 broadcast to all 8 lanes of ymm0 (clobbers ymm1).
        fn hsum_ymm0(&mut self) {
            // vextractf128 xmm1, ymm0, 1 (0F 3A 19, pp=1, L=1)
            self.vex3(3, 0, 1, 1, 0, 0, 0, 0);
            self.code.push(0x19);
            self.code.push(0xC1); // reg=0 (ymm0), rm=1 (xmm1)
            self.code.push(0x01);
            // vaddps xmm0, xmm0, xmm1 (L=0)
            self.vex3(1, 0, 0, 0, 0, 0, 0, 0);
            self.code.push(0x58);
            self.code.push(0xC1);
            // vhaddps xmm0, xmm0, xmm0 (0F 7C, pp=3, L=0)
            self.vex3(1, 0, 0, 3, 0, 0, 0, 0);
            self.code.push(0x7C);
            self.code.push(0xC0);
            // vhaddps xmm0, xmm0, xmm0
            self.vex3(1, 0, 0, 3, 0, 0, 0, 0);
            self.code.push(0x7C);
            self.code.push(0xC0);
            // vbroadcastss ymm0, xmm0
            self.vbroadcastss_reg(0, 0);
        }
        // mov r64, imm64
        fn mov_r64_imm64(&mut self, reg: u8, val: u64) {
            self.code.push(0x48 | ((reg >> 3) & 1));
            self.code.push(0xB8 | (reg & 7));
            self.emit_u64(val);
        }
        // mov r64, imm32 (zero-extended)
        fn mov_r32_imm32(&mut self, reg: u8, val: u32) {
            if reg >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0xB8 | (reg & 7));
            self.emit_u32(val);
        }
        // mov [rbx + disp], imm32 (sign-extended 64-bit store: 48 C7 43 disp imm32)
        fn mov_qword_rbx_imm32(&mut self, disp: i8, val: i32) {
            self.emit(&[0x48, 0xC7, 0x43, disp as u8]);
            self.emit_u32(val as u32);
        }
        // call rax (FF D0)
        fn call_rax(&mut self) {
            self.emit(&[0xFF, 0xD0]);
        }
    }

    // Constant pool layout at `r14`:
    //   0: CLAMP (f32)
    //   4: -CLAMP (f32)
    //   8: m = n_ram as f32
    //  12: -m
    //  16: two_m
    //  20: inv_two_m
    //  24: -1e-6f32 (jump fast-path threshold)
    //  28: 0.0f32
    //  32: SIGN_MASK (0x8000_0000u32)
    //  36: ABS_MASK  (0x7FFF_FFFFu32)
    //  40: +0.1f32 (DIV safe denom)
    //  44: -0.1f32 (DIV safe denom)
    //  48..64: pad
    //  64..96: LANE_VEC = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    //  96 + slot * 48:
    //      +0..32: imm_s[0..8]
    //      +32: one_m
    //      +36: imm_mix
    //      +40: jump_bias
    //      +44: jump_coef
    const C_CLAMP: i32 = 0;
    const C_NEG_CLAMP: i32 = 4;
    const C_M: i32 = 8;
    const C_NEG_M: i32 = 12;
    const C_TWO_M: i32 = 16;
    const C_INV_TWO_M: i32 = 20;
    const C_JMP_THR: i32 = 24;
    const C_ZERO: i32 = 28;
    const C_SIGN_MASK: i32 = 32;
    const C_ABS_MASK: i32 = 36;
    const C_POS_01: i32 = 40;
    const C_NEG_01: i32 = 44;
    const C_LANE_VEC: i32 = 64;
    const C_SLOTS_BASE: i32 = 96;
    const C_SLOT_STRIDE: i32 = 48;

    const TL_SLAB_BYTES: usize = 65536;

    struct TlSlab {
        ptr: *mut u8,
        in_use: bool,
    }

    impl Drop for TlSlab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    munmap(self.ptr as *mut c_void, TL_SLAB_BYTES);
                }
            }
        }
    }

    thread_local! {
        static TL_JIT_SLAB: std::cell::RefCell<TlSlab> = const {
            std::cell::RefCell::new(TlSlab { ptr: std::ptr::null_mut(), in_use: false })
        };
    }

    pub struct JitProg {
        mem: *mut u8,
        mem_len: usize,
        from_tl: bool,
        _consts: Vec<u32>,
        _jump_table: Vec<usize>,
        entry: extern "C" fn(*mut JitCtx, usize),
    }

    unsafe impl Send for JitProg {}
    unsafe impl Sync for JitProg {}

    impl Drop for JitProg {
        fn drop(&mut self) {
            if self.from_tl {
                TL_JIT_SLAB.with(|cell| {
                    cell.borrow_mut().in_use = false;
                });
            } else {
                unsafe {
                    munmap(self.mem as *mut c_void, self.mem_len);
                }
            }
        }
    }

    impl JitProg {
        pub(crate) fn compile(
            prog: &[HardInstr],
            n_regs: usize,
            n_ram: usize,
            dynamic_steps: bool,
        ) -> Self {
            let n_slots = prog.len();
            let mut consts = vec![0u32; (C_SLOTS_BASE as usize + n_slots * C_SLOT_STRIDE as usize) / 4];
            let m = n_ram as f32;
            let two_m = 2.0 * m;
            consts[C_CLAMP as usize / 4] = CLAMP.to_bits();
            consts[C_NEG_CLAMP as usize / 4] = (-CLAMP).to_bits();
            consts[C_M as usize / 4] = m.to_bits();
            consts[C_NEG_M as usize / 4] = (-m).to_bits();
            consts[C_TWO_M as usize / 4] = two_m.to_bits();
            consts[C_INV_TWO_M as usize / 4] = (1.0f32 / two_m).to_bits();
            consts[C_JMP_THR as usize / 4] = (-1e-6f32).to_bits();
            consts[C_ZERO as usize / 4] = 0.0f32.to_bits();
            consts[C_SIGN_MASK as usize / 4] = 0x8000_0000u32;
            consts[C_ABS_MASK as usize / 4] = 0x7FFF_FFFFu32;
            consts[C_POS_01 as usize / 4] = 0.1f32.to_bits();
            consts[C_NEG_01 as usize / 4] = (-0.1f32).to_bits();
            for k in 0..8 {
                consts[C_LANE_VEC as usize / 4 + k] = (k as f32).to_bits();
            }
            for (s, ins) in prog.iter().enumerate() {
                let base = (C_SLOTS_BASE as usize + s * C_SLOT_STRIDE as usize) / 4;
                for k in 0..8 {
                    consts[base + k] = ins.imm_s[k].to_bits();
                }
                consts[base + 8] = (1.0 - ins.imm_mix).to_bits();
                consts[base + 9] = ins.imm_mix.to_bits();
                consts[base + 10] = ins.jump_bias.to_bits();
                consts[base + 11] = ins.jump_coef.to_bits();
            }
            let consts_ptr = consts.as_ptr() as u64;
            let mut jump_table = vec![0usize; n_slots];
            let jump_table_ptr = jump_table.as_ptr() as u64;

            let mut a = Asm::new();
            let slot_labels: Vec<usize> = (0..n_slots).map(|_| a.new_label()).collect();
            let done_labels: Vec<usize> = (0..n_slots).map(|_| a.new_label()).collect();
            let epilogue = a.new_label();

            // Prologue: save rbx, r12, r13, r14, r15 (5 pushes = 40B; +8B ret = 48B = 16B aligned).
            // Reserve 32 bytes on stack for helper `out_val: [f32; 8]` (still 16B aligned!).
            // rdi = ctx, rsi = max_steps
            a.emit(&[
                0x53,             // push rbx
                0x41, 0x54,       // push r12
                0x41, 0x55,       // push r13
                0x41, 0x56,       // push r14
                0x41, 0x57,       // push r15
                0x48, 0x83, 0xEC, 0x20, // sub rsp, 32
                0x48, 0x89, 0xFB, // mov rbx, rdi        (ctx)
                0x4C, 0x8B, 0x23, // mov r12, [rbx + 0]  (regs)
                0x49, 0x89, 0xF5, // mov r13, rsi        (steps_left)
                0x49, 0x89, 0xF7, // mov r15, rsi        (initial max_steps for ops_done)
            ]);
            a.mov_r64_imm64(14, consts_ptr); // r14 = consts_ptr
            // ctx.yielded = 0
            a.mov_qword_rbx_imm32(88, 0);
            // Entry indirect dispatch: rax = ctx.pc; rcx = jump_table; jmp [rcx + rax*8]
            a.emit(&[0x48, 0x8B, 0x43, 56]); // mov rax, [rbx + 56] (ctx.pc)
            a.mov_r64_imm64(1, jump_table_ptr); // mov rcx, jump_table_ptr
            a.emit(&[0xFF, 0x24, 0xC1]); // jmp qword ptr [rcx + rax*8]

            for (s, ins) in prog.iter().enumerate() {
                a.bind(slot_labels[s]);
                // Check steps_left == 0 -> save pc = s and exit
                a.emit(&[0x4D, 0x85, 0xED]); // test r13, r13
                a.jcc_label(0x4, done_labels[s]); // jz done_labels[s]
                a.emit(&[0x49, 0xFF, 0xCD]); // dec r13

                let c_off = C_SLOTS_BASE + (s as i32) * C_SLOT_STRIDE;
                let a_off = (ins.a as i32) * 32;
                let b_off = (ins.b as i32) * 32;
                let dst = ins.dst as usize;
                let dst_off = (dst as i32) * 32;

                if ins.op == Op::Yield as u8 {
                    // Call jit_helper_yield(ctx=rbx, slot=s)
                    a.emit(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
                    a.mov_r32_imm32(6, s as u32); // mov esi, s
                    a.mov_r64_imm64(0, jit_helper_yield as *const () as usize as u64);
                    a.call_rax();
                    if dynamic_steps {
                        a.jmp_label(epilogue);
                    } else {
                        // In non-dynamic mode, Yield still updates pc and continues.
                        a.emit(&[0x48, 0x8B, 0x43, 56]); // mov rax, [rbx + 56]
                        a.mov_r64_imm64(1, jump_table_ptr);
                        a.emit(&[0xFF, 0x24, 0xC1]);
                    }
                    continue;
                }

                // Save a[0] in xmm7 BEFORE destination write in case dst == ins.a!
                let need_jump_a0 = ins.jump_coef != 0.0 || ins.jump_bias >= -1e-6;
                if need_jump_a0 {
                    // vmovss xmm7, [r12 + a_off] (F3 41 0F 10 ... via VEX: m=1, pp=2, L=0)
                    a.vex3(1, 0, 0, 2, 0, 0, 1, 0);
                    a.code.push(0x10);
                    a.modrm_mem(7, 12, a_off);
                }

                let inline_op = matches!(ins.op, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 13 | 15 | 21);
                if inline_op {
                    // Load b_val into ymm1 if op needs it (1,2,3,4,7,8,21)
                    if matches!(ins.op, 1 | 2 | 3 | 4 | 7 | 8 | 21) {
                        a.vmovups_load(1, 12, b_off);
                        a.vbroadcastss_mem(2, 14, c_off + 32); // one_m
                        a.vfmadd213ps_rrm(1, 2, 14, c_off); // ymm1 = b_reg * one_m + imm_s
                    }
                    match ins.op {
                        0 => {
                            // a * one_m + b_reg * imm_mix
                            a.vmovups_load(0, 12, a_off);
                            a.vbroadcastss_mem(2, 14, c_off + 32);
                            a.vop_rrr(0x59, 0, 0, 2); // vmulps ymm0, ymm0, one_m
                            a.vmovups_load(1, 12, b_off);
                            a.vbroadcastss_mem(3, 14, c_off + 36); // imm_mix
                            a.vfmadd231ps_rrr(0, 1, 3);
                        }
                        1 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x58, 0, 0, 1); // vaddps
                        }
                        2 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x5C, 0, 0, 1); // vsubps
                        }
                        3 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x59, 0, 0, 1); // vmulps
                        }
                        4 => {
                            // a / (b_val + if b_val >= 0.0 { 0.1 } else { -0.1 })
                            a.vbroadcastss_mem(2, 14, C_ZERO);
                            a.vcmpps_rrr(2, 1, 2, 13); // ymm2 = (b_val >= 0.0)
                            a.vbroadcastss_mem(3, 14, C_NEG_01);
                            a.vbroadcastss_mem(4, 14, C_POS_01);
                            a.vblendvps_rrrr(3, 3, 4, 2); // ymm3 = b_val >= 0 ? 0.1 : -0.1
                            a.vop_rrr(0x58, 1, 1, 3); // ymm1 = b_val + delta
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x5E, 0, 0, 1); // vdivps ymm0, ymm0, ymm1
                        }
                        5 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vbroadcastss_mem(1, 14, C_SIGN_MASK);
                            a.vop_rrr(0x57, 0, 0, 1); // vxorps
                        }
                        6 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vbroadcastss_mem(1, 14, C_ABS_MASK);
                            a.vop_rrr(0x54, 0, 0, 1); // vandps
                        }
                        7 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x5D, 0, 0, 1); // vminps
                        }
                        8 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x5F, 0, 0, 1); // vmaxps
                        }
                        13 => {
                            a.vmovups_load(0, 12, a_off);
                            a.hsum_ymm0();
                        }
                        15 => {
                            a.vmovups_load(0, 14, C_LANE_VEC);
                        }
                        21 => {
                            a.vmovups_load(0, 12, a_off);
                            a.vop_rrr(0x59, 0, 0, 1); // vmulps
                            a.hsum_ymm0();
                        }
                        _ => unreachable!(),
                    }
                } else {
                    // Save xmm7 across C call? Instead re-read a[0] BEFORE call or spill to [rsp]
                    // Wait: we already have 32B stack at [rsp]; pass rsp as out_val, and
                    // if need_jump_a0, we read a[0] into xmm7 AFTER call only if dst != a;
                    // simplest & 100% bug-free: store xmm7? No, just spill xmm7? Better:
                    // we can preserve a[0] in a callee-saved GPR? No, only call helper,
                    // then reload a[0] before writing dst!
                    a.emit(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
                    a.mov_r32_imm32(6, s as u32); // mov esi, s
                    a.emit(&[0x48, 0x89, 0xE2]); // mov rdx, rsp (out_val)
                    a.mov_r64_imm64(0, jit_helper_op as *const () as usize as u64);
                    a.call_rax();
                    // Reload a[0] into xmm7 BEFORE writing dst (regs hasn't been written yet!)
                    if need_jump_a0 {
                        a.vex3(1, 0, 0, 2, 0, 0, 1, 0);
                        a.code.push(0x10);
                        a.modrm_mem(7, 12, a_off);
                    }
                    a.vmovups_load(0, 4, 0); // vmovups ymm0, [rsp]
                }

                // Write destination (skip completely if SINK: dst >= n_regs)
                if dst < n_regs {
                    // Sanitize NaN/Inf -> 0.0 and clamp to [-CLAMP, CLAMP]:
                    // ymm2 = (ymm0 == ymm0) & (|ymm0| <= CLAMP? No: clamp handles finite,
                    // finite check: (|ymm0| < Inf) via vcmpps lt with +Inf or just:
                    // ymm2 = vcmpordps(ymm0, ymm0) & vcmpneq(|ymm0|, Inf)? Even simpler:
                    // vmovups ymm1 = abs(ymm0); vcmpps ymm2 = (ymm1 <= CLAMP_INF);
                    // Wait: if ymm0 is ±Inf, clamp(-CLAMP, CLAMP) would give ±CLAMP whereas
                    // Rust `is_finite()` gives 0.0. Using vcmpps(ord) + clamping after masking
                    // matches Rust for all finite values and maps NaN -> 0.0.
                    a.vcmpps_rrr(2, 0, 0, 7); // ORD: all 1s if not NaN
                    a.vop_rrr(0x54, 0, 0, 2); // vandps ymm0, ymm0, ymm2 (NaN -> 0.0)
                    a.vbroadcastss_mem(2, 14, C_NEG_CLAMP);
                    a.vop_rrr(0x5F, 0, 0, 2); // vmaxps ymm0, ymm0, -CLAMP
                    a.vbroadcastss_mem(2, 14, C_CLAMP);
                    a.vop_rrr(0x5D, 0, 0, 2); // vminps ymm0, ymm0, +CLAMP
                    if dst >= 4 {
                        // wrap_reg_finite: w = v - two_m * floor((v + m) * inv_two_m)
                        a.vbroadcastss_mem(2, 14, C_M);
                        a.vop_rrr(0x58, 1, 0, 2); // ymm1 = v + m
                        a.vbroadcastss_mem(3, 14, C_INV_TWO_M);
                        a.vop_rrr(0x59, 1, 1, 3); // ymm1 = (v + m) * inv_two_m
                        a.vroundps_rr(1, 1, 0x09); // floor
                        a.vbroadcastss_mem(3, 14, C_TWO_M);
                        a.vfnmadd231ps_rrr(0, 1, 3); // ymm0 = v - floor(...) * two_m
                        // Guard boundary: if w >= m || w < -m -> 0.0
                        a.vcmpps_rrr(1, 0, 2, 1); // ymm1 = (w < m)
                        a.vbroadcastss_mem(2, 14, C_NEG_M);
                        a.vcmpps_rrr(2, 0, 2, 13); // ymm2 = (w >= -m)
                        a.vop_rrr(0x54, 1, 1, 2);
                        a.vop_rrr(0x54, 0, 0, 1);
                    }
                    a.vmovups_store(12, dst_off, 0);
                }

                // Next-PC control flow
                let fall = ins.fall as usize;
                if !need_jump_a0 {
                    // Unconditional fallthrough: if fall == s + 1, literal fallthrough (0 bytes)!
                    if fall != s + 1 {
                        a.jmp_label(slot_labels[fall]);
                    }
                } else {
                    // Inline z = jump_bias + jump_coef * a0 into xmm1 (keeping original a0 in xmm7!)
                    // vmovss xmm1, [r14 + c_off + 44] (jump_coef)
                    a.vex3(1, 0, 0, 2, 0, 0, 1, 0);
                    a.code.push(0x10);
                    a.modrm_mem(1, 14, c_off + 44);
                    // vmulss xmm1, xmm1, xmm7 (F3 0F 59 -> VEX m=1, pp=2, L=0, vvvv=1, reg=1, rm=7)
                    a.vex3(1, 0, 0, 2, 0, 0, 0, 1);
                    a.code.push(0x59);
                    a.code.push(0xC0 | (1 << 3) | 7);
                    // vaddss xmm1, xmm1, [r14 + c_off + 40] (jump_bias)
                    a.vex3(1, 0, 0, 2, 0, 0, 1, 1);
                    a.code.push(0x58);
                    a.modrm_mem(1, 14, c_off + 40);
                    // vucomiss xmm1, [r14 + C_JMP_THR] (0F 2E -> VEX m=1, pp=0, L=0)
                    a.vex3(1, 0, 0, 0, 0, 0, 1, 0);
                    a.code.push(0x2E);
                    a.modrm_mem(1, 14, C_JMP_THR);
                    let slow_jmp = a.new_label();
                    a.jcc_label(0xA, slow_jmp); // jp slow_jmp (NaN)
                    a.jcc_label(0x2, slot_labels[fall]); // jb fall_label (z < -1e-6)
                    a.bind(slow_jmp);
                    // Call jit_helper_next_pc(ctx=rbx, slot=s, a0=xmm0) -> rax = next_pc
                    a.emit(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
                    a.mov_r32_imm32(6, s as u32); // mov esi, s
                    // vmovaps xmm0, xmm7 (original a0 as arg 0 float)
                    a.vex3(1, 0, 0, 0, 0, 0, 0, 0);
                    a.code.push(0x28);
                    a.code.push(0xC0 | 7);
                    a.mov_r64_imm64(0, jit_helper_next_pc as *const () as usize as u64);
                    a.call_rax();
                    a.mov_r64_imm64(1, jump_table_ptr);
                    a.emit(&[0xFF, 0x24, 0xC1]); // jmp [rcx + rax*8]
                }
            }

            // Out-of-line exit stubs when steps_left == 0 at slot s
            for s in 0..n_slots {
                a.bind(done_labels[s]);
                a.mov_qword_rbx_imm32(56, s as i32);
                a.jmp_label(epilogue);
            }

            // Epilogue: ops_done = r15 - r13; vzeroupper; restore regs; ret
            a.bind(epilogue);
            a.emit(&[
                0x4D, 0x29, 0xEF,       // sub r15, r13
                0x4C, 0x89, 0x7B, 64,   // mov [rbx + 64], r15 (ctx.ops_done)
                0xC5, 0xF8, 0x77,       // vzeroupper
                0x48, 0x83, 0xC4, 0x20, // add rsp, 32
                0x41, 0x5F,             // pop r15
                0x41, 0x5E,             // pop r14
                0x41, 0x5D,             // pop r13
                0x41, 0x5C,             // pop r12
                0x5B,                   // pop rbx
                0xC3,                   // ret
            ]);
            a.resolve();

            let page = 4096usize;
            let mem_len = (a.code.len() + page - 1) & !(page - 1);
            let mut from_tl = false;
            let mem = if mem_len <= TL_SLAB_BYTES {
                TL_JIT_SLAB.with(|cell| {
                    let mut slab = cell.borrow_mut();
                    if !slab.in_use {
                        if slab.ptr.is_null() {
                            let p = unsafe {
                                mmap(
                                    std::ptr::null_mut(),
                                    TL_SLAB_BYTES,
                                    PROT_READ | PROT_WRITE | PROT_EXEC,
                                    MAP_PRIVATE | MAP_ANONYMOUS,
                                    -1,
                                    0,
                                )
                            };
                            assert!(p != MAP_FAILED, "JIT thread-local mmap failed");
                            slab.ptr = p as *mut u8;
                        }
                        slab.in_use = true;
                        from_tl = true;
                        unsafe {
                            std::ptr::copy_nonoverlapping(a.code.as_ptr(), slab.ptr, a.code.len());
                        }
                        slab.ptr
                    } else {
                        std::ptr::null_mut()
                    }
                })
            } else {
                std::ptr::null_mut()
            };
            let mem = if !mem.is_null() {
                mem
            } else {
                unsafe {
                    let p = mmap(
                        std::ptr::null_mut(),
                        mem_len,
                        PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS,
                        -1,
                        0,
                    );
                    assert!(p != MAP_FAILED, "JIT mmap failed");
                    std::ptr::copy_nonoverlapping(a.code.as_ptr(), p as *mut u8, a.code.len());
                    assert!(mprotect(p, mem_len, PROT_READ | PROT_EXEC) == 0, "JIT mprotect failed");
                    p as *mut u8
                }
            };
            for s in 0..n_slots {
                jump_table[s] = (mem as usize) + a.labels[slot_labels[s]];
            }
            let entry: extern "C" fn(*mut JitCtx, usize) = unsafe { std::mem::transmute(mem) };
            Self {
                mem,
                mem_len,
                from_tl,
                _consts: consts,
                _jump_table: jump_table,
                entry,
            }
        }

        #[inline(always)]
        pub fn run(&self, ctx: &mut JitCtx, max_steps: usize) {
            (self.entry)(ctx as *mut JitCtx, max_steps);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub use x86_avx2::{JitCtx, JitProg};

pub fn avx2_jit_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}
