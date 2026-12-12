theory Rust_Faq_Initialization
  imports Rust_Faq_Cone
begin

text \<open>The extracted initial layout covers required coordinates and the
actual source port lookup. The non-port latent and physical-reader branches,
frame guard, and full initialized word values remain separate obligations.\<close>

definition faq_expected_port :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "faq_expected_port x y =
    (if (x,y) = (5,4) then Some 0 else if (x,y) = (9,4) then Some 1
     else if (x,y) = (5,7) then Some 2 else if (x,y) = (9,7) then Some 3
     else if (x,y) = (5,10) then Some 4 else if (x,y) = (9,10) then Some 5
     else None)"

theorem rust_faq_initial_port_layout_refines:
  "rust_faq_init_sources = map (\<lambda>i. (i, i mod 16, i div 16,
      faq_expected_port (i mod 16) (i div 16))) (rust_faq_required ! 0)"
  by eval

end
