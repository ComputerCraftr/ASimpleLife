theory Rust_D4_Tile_Kernel
  imports Rust_D4_Morton_Shallow
begin

lemma tile_mirror_bit0:
  "bit (rust_tile_mx w) 0 = bit (rust_morton_level_three 4 w) 0"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit1:
  "bit (rust_tile_mx w) 1 = bit (rust_morton_level_three 4 w) 1"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit2:
  "bit (rust_tile_mx w) 2 = bit (rust_morton_level_three 4 w) 2"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit3:
  "bit (rust_tile_mx w) 3 = bit (rust_morton_level_three 4 w) 3"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit4:
  "bit (rust_tile_mx w) 4 = bit (rust_morton_level_three 4 w) 4"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit5:
  "bit (rust_tile_mx w) 5 = bit (rust_morton_level_three 4 w) 5"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit6:
  "bit (rust_tile_mx w) 6 = bit (rust_morton_level_three 4 w) 6"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit7:
  "bit (rust_tile_mx w) 7 = bit (rust_morton_level_three 4 w) 7"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit8:
  "bit (rust_tile_mx w) 8 = bit (rust_morton_level_three 4 w) 8"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit9:
  "bit (rust_tile_mx w) 9 = bit (rust_morton_level_three 4 w) 9"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit10:
  "bit (rust_tile_mx w) 10 = bit (rust_morton_level_three 4 w) 10"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit11:
  "bit (rust_tile_mx w) 11 = bit (rust_morton_level_three 4 w) 11"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit12:
  "bit (rust_tile_mx w) 12 = bit (rust_morton_level_three 4 w) 12"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit13:
  "bit (rust_tile_mx w) 13 = bit (rust_morton_level_three 4 w) 13"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit14:
  "bit (rust_tile_mx w) 14 = bit (rust_morton_level_three 4 w) 14"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit15:
  "bit (rust_tile_mx w) 15 = bit (rust_morton_level_three 4 w) 15"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit16:
  "bit (rust_tile_mx w) 16 = bit (rust_morton_level_three 4 w) 16"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit17:
  "bit (rust_tile_mx w) 17 = bit (rust_morton_level_three 4 w) 17"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit18:
  "bit (rust_tile_mx w) 18 = bit (rust_morton_level_three 4 w) 18"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit19:
  "bit (rust_tile_mx w) 19 = bit (rust_morton_level_three 4 w) 19"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit20:
  "bit (rust_tile_mx w) 20 = bit (rust_morton_level_three 4 w) 20"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit21:
  "bit (rust_tile_mx w) 21 = bit (rust_morton_level_three 4 w) 21"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit22:
  "bit (rust_tile_mx w) 22 = bit (rust_morton_level_three 4 w) 22"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_mirror_bit23:
  "bit (rust_tile_mx w) 23 = bit (rust_morton_level_three 4 w) 23"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_mirror_bit24:
  "bit (rust_tile_mx w) 24 = bit (rust_morton_level_three 4 w) 24"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit25:
  "bit (rust_tile_mx w) 25 = bit (rust_morton_level_three 4 w) 25"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit26:
  "bit (rust_tile_mx w) 26 = bit (rust_morton_level_three 4 w) 26"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit27:
  "bit (rust_tile_mx w) 27 = bit (rust_morton_level_three 4 w) 27"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit28:
  "bit (rust_tile_mx w) 28 = bit (rust_morton_level_three 4 w) 28"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit29:
  "bit (rust_tile_mx w) 29 = bit (rust_morton_level_three 4 w) 29"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit30:
  "bit (rust_tile_mx w) 30 = bit (rust_morton_level_three 4 w) 30"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit31:
  "bit (rust_tile_mx w) 31 = bit (rust_morton_level_three 4 w) 31"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit32:
  "bit (rust_tile_mx w) 32 = bit (rust_morton_level_three 4 w) 32"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit33:
  "bit (rust_tile_mx w) 33 = bit (rust_morton_level_three 4 w) 33"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit34:
  "bit (rust_tile_mx w) 34 = bit (rust_morton_level_three 4 w) 34"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit35:
  "bit (rust_tile_mx w) 35 = bit (rust_morton_level_three 4 w) 35"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit36:
  "bit (rust_tile_mx w) 36 = bit (rust_morton_level_three 4 w) 36"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit37:
  "bit (rust_tile_mx w) 37 = bit (rust_morton_level_three 4 w) 37"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit38:
  "bit (rust_tile_mx w) 38 = bit (rust_morton_level_three 4 w) 38"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit39:
  "bit (rust_tile_mx w) 39 = bit (rust_morton_level_three 4 w) 39"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit40:
  "bit (rust_tile_mx w) 40 = bit (rust_morton_level_three 4 w) 40"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit41:
  "bit (rust_tile_mx w) 41 = bit (rust_morton_level_three 4 w) 41"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit42:
  "bit (rust_tile_mx w) 42 = bit (rust_morton_level_three 4 w) 42"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit43:
  "bit (rust_tile_mx w) 43 = bit (rust_morton_level_three 4 w) 43"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit44:
  "bit (rust_tile_mx w) 44 = bit (rust_morton_level_three 4 w) 44"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit45:
  "bit (rust_tile_mx w) 45 = bit (rust_morton_level_three 4 w) 45"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit46:
  "bit (rust_tile_mx w) 46 = bit (rust_morton_level_three 4 w) 46"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit47:
  "bit (rust_tile_mx w) 47 = bit (rust_morton_level_three 4 w) 47"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit48:
  "bit (rust_tile_mx w) 48 = bit (rust_morton_level_three 4 w) 48"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit49:
  "bit (rust_tile_mx w) 49 = bit (rust_morton_level_three 4 w) 49"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit50:
  "bit (rust_tile_mx w) 50 = bit (rust_morton_level_three 4 w) 50"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit51:
  "bit (rust_tile_mx w) 51 = bit (rust_morton_level_three 4 w) 51"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit52:
  "bit (rust_tile_mx w) 52 = bit (rust_morton_level_three 4 w) 52"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit53:
  "bit (rust_tile_mx w) 53 = bit (rust_morton_level_three 4 w) 53"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit54:
  "bit (rust_tile_mx w) 54 = bit (rust_morton_level_three 4 w) 54"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit55:
  "bit (rust_tile_mx w) 55 = bit (rust_morton_level_three 4 w) 55"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit56:
  "bit (rust_tile_mx w) 56 = bit (rust_morton_level_three 4 w) 56"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit57:
  "bit (rust_tile_mx w) 57 = bit (rust_morton_level_three 4 w) 57"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit58:
  "bit (rust_tile_mx w) 58 = bit (rust_morton_level_three 4 w) 58"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit59:
  "bit (rust_tile_mx w) 59 = bit (rust_morton_level_three 4 w) 59"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit60:
  "bit (rust_tile_mx w) 60 = bit (rust_morton_level_three 4 w) 60"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit61:
  "bit (rust_tile_mx w) 61 = bit (rust_morton_level_three 4 w) 61"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit62:
  "bit (rust_tile_mx w) 62 = bit (rust_morton_level_three 4 w) 62"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_mirror_bit63:
  "bit (rust_tile_mx w) 63 = bit (rust_morton_level_three 4 w) 63"
  by (simp only: rust_tile_mx_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

theorem tile_mirror_is_morton:
  "rust_tile_mx w = rust_morton_level_three 4 w"
proof (rule bit_eqI)
  fix n
  show "bit (rust_tile_mx w) n = bit (rust_morton_level_three 4 w) n"
  proof (cases "n < 64")
    case True
    have cases: "n = 0 \<or> n = 1 \<or> n = 2 \<or> n = 3 \<or> n = 4 \<or> n = 5 \<or> n = 6 \<or> n = 7 \<or> n = 8 \<or> n = 9 \<or> n = 10 \<or> n = 11 \<or> n = 12 \<or> n = 13 \<or> n = 14 \<or> n = 15 \<or> n = 16 \<or> n = 17 \<or> n = 18 \<or> n = 19 \<or> n = 20 \<or> n = 21 \<or> n = 22 \<or> n = 23 \<or> n = 24 \<or> n = 25 \<or> n = 26 \<or> n = 27 \<or> n = 28 \<or> n = 29 \<or> n = 30 \<or> n = 31 \<or> n = 32 \<or> n = 33 \<or> n = 34 \<or> n = 35 \<or> n = 36 \<or> n = 37 \<or> n = 38 \<or> n = 39 \<or> n = 40 \<or> n = 41 \<or> n = 42 \<or> n = 43 \<or> n = 44 \<or> n = 45 \<or> n = 46 \<or> n = 47 \<or> n = 48 \<or> n = 49 \<or> n = 50 \<or> n = 51 \<or> n = 52 \<or> n = 53 \<or> n = 54 \<or> n = 55 \<or> n = 56 \<or> n = 57 \<or> n = 58 \<or> n = 59 \<or> n = 60 \<or> n = 61 \<or> n = 62 \<or> n = 63" using True by arith
    show ?thesis using cases by (elim disjE; simp only: tile_mirror_bit0 tile_mirror_bit1 tile_mirror_bit2 tile_mirror_bit3 tile_mirror_bit4 tile_mirror_bit5 tile_mirror_bit6 tile_mirror_bit7 tile_mirror_bit8 tile_mirror_bit9 tile_mirror_bit10 tile_mirror_bit11 tile_mirror_bit12 tile_mirror_bit13 tile_mirror_bit14 tile_mirror_bit15 tile_mirror_bit16 tile_mirror_bit17 tile_mirror_bit18 tile_mirror_bit19 tile_mirror_bit20 tile_mirror_bit21 tile_mirror_bit22 tile_mirror_bit23 tile_mirror_bit24 tile_mirror_bit25 tile_mirror_bit26 tile_mirror_bit27 tile_mirror_bit28 tile_mirror_bit29 tile_mirror_bit30 tile_mirror_bit31 tile_mirror_bit32 tile_mirror_bit33 tile_mirror_bit34 tile_mirror_bit35 tile_mirror_bit36 tile_mirror_bit37 tile_mirror_bit38 tile_mirror_bit39 tile_mirror_bit40 tile_mirror_bit41 tile_mirror_bit42 tile_mirror_bit43 tile_mirror_bit44 tile_mirror_bit45 tile_mirror_bit46 tile_mirror_bit47 tile_mirror_bit48 tile_mirror_bit49 tile_mirror_bit50 tile_mirror_bit51 tile_mirror_bit52 tile_mirror_bit53 tile_mirror_bit54 tile_mirror_bit55 tile_mirror_bit56 tile_mirror_bit57 tile_mirror_bit58 tile_mirror_bit59 tile_mirror_bit60 tile_mirror_bit61 tile_mirror_bit62 tile_mirror_bit63)
  next
    case False
    then show ?thesis by (auto dest: bit_imp_le_length)
  qed
qed

lemma tile_transpose_bit0:
  "bit (rust_tile_transpose w) 0 = bit (rust_morton_level_three 7 w) 0"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit1:
  "bit (rust_tile_transpose w) 1 = bit (rust_morton_level_three 7 w) 1"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_transpose_bit2:
  "bit (rust_tile_transpose w) 2 = bit (rust_morton_level_three 7 w) 2"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_transpose_bit3:
  "bit (rust_tile_transpose w) 3 = bit (rust_morton_level_three 7 w) 3"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit4:
  "bit (rust_tile_transpose w) 4 = bit (rust_morton_level_three 7 w) 4"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit5:
  "bit (rust_tile_transpose w) 5 = bit (rust_morton_level_three 7 w) 5"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit6:
  "bit (rust_tile_transpose w) 6 = bit (rust_morton_level_three 7 w) 6"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit7:
  "bit (rust_tile_transpose w) 7 = bit (rust_morton_level_three 7 w) 7"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit8:
  "bit (rust_tile_transpose w) 8 = bit (rust_morton_level_three 7 w) 8"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit9:
  "bit (rust_tile_transpose w) 9 = bit (rust_morton_level_three 7 w) 9"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit10:
  "bit (rust_tile_transpose w) 10 = bit (rust_morton_level_three 7 w) 10"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit11:
  "bit (rust_tile_transpose w) 11 = bit (rust_morton_level_three 7 w) 11"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit12:
  "bit (rust_tile_transpose w) 12 = bit (rust_morton_level_three 7 w) 12"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit13:
  "bit (rust_tile_transpose w) 13 = bit (rust_morton_level_three 7 w) 13"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit14:
  "bit (rust_tile_transpose w) 14 = bit (rust_morton_level_three 7 w) 14"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit15:
  "bit (rust_tile_transpose w) 15 = bit (rust_morton_level_three 7 w) 15"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit16:
  "bit (rust_tile_transpose w) 16 = bit (rust_morton_level_three 7 w) 16"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit17:
  "bit (rust_tile_transpose w) 17 = bit (rust_morton_level_three 7 w) 17"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit18:
  "bit (rust_tile_transpose w) 18 = bit (rust_morton_level_three 7 w) 18"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit19:
  "bit (rust_tile_transpose w) 19 = bit (rust_morton_level_three 7 w) 19"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit20:
  "bit (rust_tile_transpose w) 20 = bit (rust_morton_level_three 7 w) 20"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit21:
  "bit (rust_tile_transpose w) 21 = bit (rust_morton_level_three 7 w) 21"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit22:
  "bit (rust_tile_transpose w) 22 = bit (rust_morton_level_three 7 w) 22"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_transpose_bit23:
  "bit (rust_tile_transpose w) 23 = bit (rust_morton_level_three 7 w) 23"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; simp add: numeral_eq_Suc; (blast)?)

lemma tile_transpose_bit24:
  "bit (rust_tile_transpose w) 24 = bit (rust_morton_level_three 7 w) 24"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit25:
  "bit (rust_tile_transpose w) 25 = bit (rust_morton_level_three 7 w) 25"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit26:
  "bit (rust_tile_transpose w) 26 = bit (rust_morton_level_three 7 w) 26"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit27:
  "bit (rust_tile_transpose w) 27 = bit (rust_morton_level_three 7 w) 27"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit28:
  "bit (rust_tile_transpose w) 28 = bit (rust_morton_level_three 7 w) 28"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit29:
  "bit (rust_tile_transpose w) 29 = bit (rust_morton_level_three 7 w) 29"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit30:
  "bit (rust_tile_transpose w) 30 = bit (rust_morton_level_three 7 w) 30"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit31:
  "bit (rust_tile_transpose w) 31 = bit (rust_morton_level_three 7 w) 31"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit32:
  "bit (rust_tile_transpose w) 32 = bit (rust_morton_level_three 7 w) 32"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit33:
  "bit (rust_tile_transpose w) 33 = bit (rust_morton_level_three 7 w) 33"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit34:
  "bit (rust_tile_transpose w) 34 = bit (rust_morton_level_three 7 w) 34"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit35:
  "bit (rust_tile_transpose w) 35 = bit (rust_morton_level_three 7 w) 35"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit36:
  "bit (rust_tile_transpose w) 36 = bit (rust_morton_level_three 7 w) 36"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit37:
  "bit (rust_tile_transpose w) 37 = bit (rust_morton_level_three 7 w) 37"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit38:
  "bit (rust_tile_transpose w) 38 = bit (rust_morton_level_three 7 w) 38"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit39:
  "bit (rust_tile_transpose w) 39 = bit (rust_morton_level_three 7 w) 39"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit40:
  "bit (rust_tile_transpose w) 40 = bit (rust_morton_level_three 7 w) 40"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit41:
  "bit (rust_tile_transpose w) 41 = bit (rust_morton_level_three 7 w) 41"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit42:
  "bit (rust_tile_transpose w) 42 = bit (rust_morton_level_three 7 w) 42"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit43:
  "bit (rust_tile_transpose w) 43 = bit (rust_morton_level_three 7 w) 43"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit44:
  "bit (rust_tile_transpose w) 44 = bit (rust_morton_level_three 7 w) 44"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit45:
  "bit (rust_tile_transpose w) 45 = bit (rust_morton_level_three 7 w) 45"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit46:
  "bit (rust_tile_transpose w) 46 = bit (rust_morton_level_three 7 w) 46"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit47:
  "bit (rust_tile_transpose w) 47 = bit (rust_morton_level_three 7 w) 47"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit48:
  "bit (rust_tile_transpose w) 48 = bit (rust_morton_level_three 7 w) 48"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit49:
  "bit (rust_tile_transpose w) 49 = bit (rust_morton_level_three 7 w) 49"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit50:
  "bit (rust_tile_transpose w) 50 = bit (rust_morton_level_three 7 w) 50"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit51:
  "bit (rust_tile_transpose w) 51 = bit (rust_morton_level_three 7 w) 51"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit52:
  "bit (rust_tile_transpose w) 52 = bit (rust_morton_level_three 7 w) 52"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit53:
  "bit (rust_tile_transpose w) 53 = bit (rust_morton_level_three 7 w) 53"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit54:
  "bit (rust_tile_transpose w) 54 = bit (rust_morton_level_three 7 w) 54"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit55:
  "bit (rust_tile_transpose w) 55 = bit (rust_morton_level_three 7 w) 55"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit56:
  "bit (rust_tile_transpose w) 56 = bit (rust_morton_level_three 7 w) 56"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit57:
  "bit (rust_tile_transpose w) 57 = bit (rust_morton_level_three 7 w) 57"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit58:
  "bit (rust_tile_transpose w) 58 = bit (rust_morton_level_three 7 w) 58"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit59:
  "bit (rust_tile_transpose w) 59 = bit (rust_morton_level_three 7 w) 59"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit60:
  "bit (rust_tile_transpose w) 60 = bit (rust_morton_level_three 7 w) 60"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit61:
  "bit (rust_tile_transpose w) 61 = bit (rust_morton_level_three 7 w) 61"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit62:
  "bit (rust_tile_transpose w) 62 = bit (rust_morton_level_three 7 w) 62"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

lemma tile_transpose_bit63:
  "bit (rust_tile_transpose w) 63 = bit (rust_morton_level_three 7 w) 63"
  by (simp only: rust_tile_transpose_def rust_tile_swap_def Let_def bit_xor_iff bit_and_iff bit_drop_bit_eq bit_push_bit_iff comp_apply possible_bit_word morton_origins_bit;
      simp add: morton_origins_def digit_origins_def rust_uniform_quad_perms_def; (blast)?)

theorem tile_transpose_is_morton:
  "rust_tile_transpose w = rust_morton_level_three 7 w"
proof (rule bit_eqI)
  fix n
  show "bit (rust_tile_transpose w) n = bit (rust_morton_level_three 7 w) n"
  proof (cases "n < 64")
    case True
    have cases: "n = 0 \<or> n = 1 \<or> n = 2 \<or> n = 3 \<or> n = 4 \<or> n = 5 \<or> n = 6 \<or> n = 7 \<or> n = 8 \<or> n = 9 \<or> n = 10 \<or> n = 11 \<or> n = 12 \<or> n = 13 \<or> n = 14 \<or> n = 15 \<or> n = 16 \<or> n = 17 \<or> n = 18 \<or> n = 19 \<or> n = 20 \<or> n = 21 \<or> n = 22 \<or> n = 23 \<or> n = 24 \<or> n = 25 \<or> n = 26 \<or> n = 27 \<or> n = 28 \<or> n = 29 \<or> n = 30 \<or> n = 31 \<or> n = 32 \<or> n = 33 \<or> n = 34 \<or> n = 35 \<or> n = 36 \<or> n = 37 \<or> n = 38 \<or> n = 39 \<or> n = 40 \<or> n = 41 \<or> n = 42 \<or> n = 43 \<or> n = 44 \<or> n = 45 \<or> n = 46 \<or> n = 47 \<or> n = 48 \<or> n = 49 \<or> n = 50 \<or> n = 51 \<or> n = 52 \<or> n = 53 \<or> n = 54 \<or> n = 55 \<or> n = 56 \<or> n = 57 \<or> n = 58 \<or> n = 59 \<or> n = 60 \<or> n = 61 \<or> n = 62 \<or> n = 63" using True by arith
    show ?thesis using cases by (elim disjE; simp only: tile_transpose_bit0 tile_transpose_bit1 tile_transpose_bit2 tile_transpose_bit3 tile_transpose_bit4 tile_transpose_bit5 tile_transpose_bit6 tile_transpose_bit7 tile_transpose_bit8 tile_transpose_bit9 tile_transpose_bit10 tile_transpose_bit11 tile_transpose_bit12 tile_transpose_bit13 tile_transpose_bit14 tile_transpose_bit15 tile_transpose_bit16 tile_transpose_bit17 tile_transpose_bit18 tile_transpose_bit19 tile_transpose_bit20 tile_transpose_bit21 tile_transpose_bit22 tile_transpose_bit23 tile_transpose_bit24 tile_transpose_bit25 tile_transpose_bit26 tile_transpose_bit27 tile_transpose_bit28 tile_transpose_bit29 tile_transpose_bit30 tile_transpose_bit31 tile_transpose_bit32 tile_transpose_bit33 tile_transpose_bit34 tile_transpose_bit35 tile_transpose_bit36 tile_transpose_bit37 tile_transpose_bit38 tile_transpose_bit39 tile_transpose_bit40 tile_transpose_bit41 tile_transpose_bit42 tile_transpose_bit43 tile_transpose_bit44 tile_transpose_bit45 tile_transpose_bit46 tile_transpose_bit47 tile_transpose_bit48 tile_transpose_bit49 tile_transpose_bit50 tile_transpose_bit51 tile_transpose_bit52 tile_transpose_bit53 tile_transpose_bit54 tile_transpose_bit55 tile_transpose_bit56 tile_transpose_bit57 tile_transpose_bit58 tile_transpose_bit59 tile_transpose_bit60 tile_transpose_bit61 tile_transpose_bit62 tile_transpose_bit63)
  next
    case False
    then show ?thesis by (auto dest: bit_imp_le_length)
  qed
qed

lemma tile_morton_all_addresses:
  "list_all (\<lambda>i. list_ex (\<lambda>x. list_ex (\<lambda>y. 63 - encoded_morton x y = i) [0..<8]) [0..<8]) [0..<64]"
  by eval

lemma tile_morton_address_complete:
  assumes "i < 64"
  obtains x y where "x < 8" "y < 8" "63 - encoded_morton x y = i"
proof -
  have all: "\<forall>i\<in>set [0..<64]. \<exists>x\<in>set [0..<8]. \<exists>y\<in>set [0..<8]. 63 - encoded_morton x y = i"
    using tile_morton_all_addresses by (simp only: list_all_iff list_ex_iff)
  have im: "i \<in> set [0..<64]" using assms by simp
  obtain x y where xm: "x \<in> set [0..<8]" and ym: "y \<in> set [0..<8]" and eq: "63 - encoded_morton x y = i"
    using all im by blast
  have xb: "x < 8" and yb: "y < 8" using xm ym by simp_all
  show thesis by (rule that[OF xb yb eq])
qed

theorem tile_morton_composition:
  assumes f: "f < 8" and g: "g < 8"
  shows "rust_morton_level_three f (rust_morton_level_three g w) =
    rust_morton_level_three (rust_d4_composition_table ! g ! f) w"
proof (rule bit_eqI)
  fix i
  show "bit (rust_morton_level_three f (rust_morton_level_three g w)) i =
    bit (rust_morton_level_three (rust_d4_composition_table ! g ! f) w) i"
  proof (cases "i < 64")
    case False
    then show ?thesis by (auto dest: bit_imp_le_length)
  next
    case True
    obtain x y where x: "x < 8" and y: "y < 8" and index: "63 - encoded_morton x y = i"
      using tile_morton_address_complete[OF True] by blast
    let ?p = "integer_square_map (rust_d4_action f) 7 (int x,int y)"
    have bounds: "0 \<le> fst ?p" "fst ?p < 8" "0 \<le> snd ?p" "snd ?p < 8"
      using x y by (cases "rust_d4_action f"; auto simp: integer_square_map_def Let_def; linarith)+
    have px: "nat (fst ?p) < 8" and py: "nat (snd ?p) < 8" using bounds by simp_all
    have gf: "rust_d4_composition_table ! g ! f < 8" by (rule d4_composition_entry_bounded[OF g f])
    have once: "bit (rust_morton_level_three f (rust_morton_level_three g w)) (63 - encoded_morton x y) =
      bit (rust_morton_level_three g w) (morton_address ?p)"
      by (rule rust_d4_morton_coordinate[OF f x y])
    have twice: "bit (rust_morton_level_three g w) (morton_address ?p) =
      bit w (morton_address (integer_square_map (rust_d4_action g) 7 ?p))"
      using rust_d4_morton_coordinate[OF g px py, where w=w] bounds
      unfolding morton_address_def by simp
    have combined: "bit (rust_morton_level_three (rust_d4_composition_table ! g ! f) w) (63 - encoded_morton x y) =
      bit w (morton_address (integer_square_map (rust_d4_action (rust_d4_composition_table ! g ! f)) 7 (int x,int y)))"
      by (rule rust_d4_morton_coordinate[OF gf x y])
    show ?thesis using once twice combined rust_d4_composition_matches_geometry[OF g f, where l=7 and x="int x" and y="int y"] index by metis
  qed
qed

lemma tile_morton_halfturn_addresses:
  "list_all (\<lambda>y. list_all (\<lambda>x. encoded_morton (7-x) (7-y) = 63 - encoded_morton x y) [0..<8]) [0..<8]"
  by eval

lemma tile_morton_halfturn_address:
  assumes "x < 8" "y < 8"
  shows "encoded_morton (7-x) (7-y) = 63 - encoded_morton x y"
proof -
  have all: "\<forall>y\<in>set [0..<8]. \<forall>x\<in>set [0..<8]. encoded_morton (7-x) (7-y) = 63 - encoded_morton x y"
    using tile_morton_halfturn_addresses by (simp only: list_all_iff)
  have x: "x \<in> set [0..<8]" and y: "y \<in> set [0..<8]" using assms by simp_all
  show ?thesis by (rule bspec[OF bspec[OF all y] x])
qed

theorem tile_reverse_is_morton:
  "word_reverse w = rust_morton_level_three 2 w"
proof (rule bit_eqI)
  fix i
  show "bit (word_reverse w) i = bit (rust_morton_level_three 2 w) i"
  proof (cases "i < 64")
    case False then show ?thesis by (auto dest: bit_imp_le_length)
  next
    case True
    obtain x y where x: "x < 8" and y: "y < 8" and index: "63 - encoded_morton x y = i"
      using tile_morton_address_complete[OF True] by blast
    have all: "\<forall>x\<in>set [0..<8]. \<forall>y\<in>set [0..<8]. encoded_morton x y < 64"
      using morton_small by (simp only: list_all_iff)
    have xm: "x \<in> set [0..<8]" and ym: "y \<in> set [0..<8]" using x y by simp_all
    have small: "encoded_morton x y < 64" using all xm ym by blast
    have xx: "nat (7 - int x) = 7 - x" and yy: "nat (7 - int y) = 7 - y"
      using x y by (simp_all add: nat_diff_distrib)
    have route: "bit (rust_morton_level_three 2 w) (63 - encoded_morton x y) = bit w (encoded_morton x y)"
      using rust_d4_morton_coordinate[where f=2 and x=x and y=y and w=w] x y tile_morton_halfturn_address[OF x y] small
      by (simp add: rust_d4_action_def integer_square_map_def morton_address_def Let_def xx yy)
    have off: "64 - Suc i = encoded_morton x y" using index small by presburger
    show ?thesis using route index True off by (simp add: bit_word_reverse_iff)
  qed
qed

lemma tile_morton_identity: "rust_morton_level_three 0 w = w"
  by (simp add: rust_morton_level_three_def)

lemma tile_candidate_actions:
  assumes "i < 8"
  shows "rust_tile_candidates w ! i = rust_morton_level_three i w"
proof -
  have cases: "i=0 \<or> i=1 \<or> i=2 \<or> i=3 \<or> i=4 \<or> i=5 \<or> i=6 \<or> i=7" using assms by arith
  show ?thesis using cases
    by (auto simp: rust_tile_candidates_def Let_def tile_mirror_is_morton tile_transpose_is_morton tile_reverse_is_morton tile_morton_composition rust_d4_composition_table_def tile_morton_identity)
qed

end
