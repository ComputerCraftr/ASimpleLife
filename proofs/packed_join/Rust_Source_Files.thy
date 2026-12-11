theory Rust_Source_Files
  imports Pure
  keywords "rust_file" :: thy_load
    and "rust_checked" :: thy_decl
begin

text \<open>The Rust frontend elaborates the donor into HOL before Isabelle
starts. This command makes the exact input bytes a checked theory dependency.
It follows the load-command interface used by Isabelle/C.\<close>

ML \<open>
  fun check_rust_file (read_file, expected) thy =
    let
      val {lines, pos, ...} = (read_file thy : Token.file);
      val actual = Message_Digest.rep (SHA256.digest (cat_lines lines));
    in
      if actual = expected then thy
      else error ("Rust input changed after elaboration" ^ Position.here pos)
    end;

  val _ =
    Outer_Syntax.command \<^command_keyword>\<open>rust_file\<close> "check the Rust input of a generated theory"
      (Resources.parse_file -- Parse.string >> (Toplevel.theory o check_rust_file));

  fun require_checked names thy =
    if Thm_Deps.has_skip_proof (maps (Global_Theory.get_thms thy) names) then
      error "The required Rust proof chain contains an admitted proof"
    else thy;

  val _ =
    Outer_Syntax.command \<^command_keyword>\<open>rust_checked\<close> "require declarations checked without proof admissions"
      (Scan.repeat1 Parse.name >> (Toplevel.theory o require_checked));
\<close>

end
