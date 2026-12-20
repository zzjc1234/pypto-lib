
NotAllocKeep.dev:	file format elf64-hiipu

Disassembly of section .text:

0000000000000000 <readback_mix_aic>:
       0:				02004880	MOV		X0, PARA_BASE
       4:				07c10000	MOVK 		X0, #0, #3
       8:				08c00000	DC_PRELOADI	[X0], #0
       c:				073afea0	MOVI 		X29, #65184
      10:				077b000f	MOVK 		X29, #15, #1
      14:				029e3880	MOV		X15, SYS_VA_BASE
      18:				02224880	MOV		X17, PARA_BASE
      1c:				003bd781	ADD.s64 	X29, X29, X15
      20:				021f0880	MOV		X15, COREID
      24:				07207fff	MOVI 		X16, #32767
      28:				026202b4	SHRI.u64 	X17, #52
      2c:				00def80a	AND.b64  	X15, X15, X16
      30:				08231002	ADDI 	X17, X17, #2
      34:				02e2020e	SHLI.b64 	X17, #14
      38:				081ef001	ADDI 	X15, X15, #1
      3c:				003af884	MADD.s64 	X29, X15, X17
      40:				083dd788	ADDI 	X30, X29, #1928
      44:				071e0000	MOVI 		X15, #0
      48:				402ef000	DCCI 		X15, #1
      4c:				41600000	END
      50:				41400000	NOP
      54:				41400000	NOP

0000000000000058 <readback_mix_aiv>:
      58:				02004880	MOV		X0, PARA_BASE
      5c:				07c10000	MOVK 		X0, #0, #3
      60:				08c00000	DC_PRELOADI	[X0], #0
      64:				073afea0	MOVI 		X29, #65184
      68:				077b000f	MOVK 		X29, #15, #1
      6c:				029e3880	MOV		X15, SYS_VA_BASE
      70:				02224880	MOV		X17, PARA_BASE
      74:				003bd781	ADD.s64 	X29, X29, X15
      78:				021f0880	MOV		X15, COREID
      7c:				07207fff	MOVI 		X16, #32767
      80:				026202b4	SHRI.u64 	X17, #52
      84:				00def80a	AND.b64  	X15, X15, X16
      88:				08231002	ADDI 	X17, X17, #2
      8c:				02e2020e	SHLI.b64 	X17, #14
      90:				081ef001	ADDI 	X15, X15, #1
      94:				003af884	MADD.s64 	X29, X15, X17
      98:				083dd788	ADDI 	X30, X29, #1928
      9c:				02004880	MOV		X0, PARA_BASE
      a0:				07c10000	MOVK 		X0, #0, #3
      a4:				0cc20000	LDP.b64 	X1, X0, [X0], #0
      a8:				07060100	MOVI 		X3, #256
      ac:				07040040	MOVI 		X2, #64
      b0:				07478000	MOVK 		X3, #32768, #1
      b4:				07854000	MOVK 		X2, #16384, #2
      b8:				07c74000	MOVK 		X3, #16384, #3
      bc:				07080000	MOVI 		X4, #0
      c0:				7488118a	MOV_OUT_TO_UB_ALIGN_V2.b32	[X4], [X1], X3, X2
      c4:				40a01280	SET_FLAGI.MTE2.MTE3  	#0 <readback_mix_aic+0x4>
      c8:				40c01280	WAIT_FLAGI.MTE2.MTE3  	#0 <readback_mix_aic+0x4>
      cc:				07020001	MOVI 		X1, #1
      d0:				07430020	MOVK 		X1, #32, #1
      d4:				07060400	MOVI 		X3, #1024
      d8:				02e01900	MOV		LOOP_SIZE_UBTOOUT, X1
      dc:				07c70004	MOVK 		X3, #4, #3
      e0:				02e23900	MOV		LOOP1_STRIDE_UBTOOUT, X3
      e4:				02e43900	MOV		LOOP2_STRIDE_UBTOOUT, X3
      e8:				07060100	MOVI 		X3, #256
      ec:				07478000	MOVK 		X3, #32768, #1
      f0:				74c04188	MOV_UB_TO_OUT_ALIGN_V2	[X0], [X4], X3, X2
      f4:				02e01900	MOV		LOOP_SIZE_UBTOOUT, X1
      f8:				071e0000	MOVI 		X15, #0
      fc:				402ef000	DCCI 		X15, #1
     100:				41600000	END
     104:				41400000	NOP
