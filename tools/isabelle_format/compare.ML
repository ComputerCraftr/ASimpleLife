(* SPDX-License-Identifier: BSD-3-Clause *)
val directory = Path.explode (the (OS.Process.getEnv "LIFE_ISABELLE_COMPARE"));
fun read name = File.read (Path.append directory (Path.basic name));
fun substring_symbols chars (start, stop) =
  let
    val a = the (Position.offset_of start) - 1;
    val b = Int.min (Vector.length chars, the (Position.offset_of stop) - 1);
  in if a >= b then "" else String.concat (map (fn n => Vector.sub (chars, n)) (a upto (b - 1))) end;
fun outer text =
  let
    val chars = Vector.fromList (Symbol.explode text);
    val keywords = Thy_Header.get_keywords (Theory.get_pure ());
    val tokens = Token.explode keywords Position.start text;
    val _ = if exists Token.is_error tokens then error "outer lexer error" else ();
    fun item t = (Token.str_of_kind (Token.kind_of t), substring_symbols chars (Token.range_of [t]));
    val _ = if String.concat (map (#2 o item) tokens) = text then () else error "outer source mismatch";
    val spans = Outer_Syntax.parse_spans (K "") tokens;
    fun tokens_of span = map item (filter_out Token.is_space (Command_Span.content span));
  in filter_out null (map tokens_of spans) end;
fun ml text =
  let
    fun label k = (case k of ML_Lex.Keyword => "kw" | ML_Lex.Ident => "id"
      | ML_Lex.Long_Ident => "long" | ML_Lex.Type_Var => "typevar" | ML_Lex.Word => "word"
      | ML_Lex.Int => "int" | ML_Lex.Real => "real" | ML_Lex.Char => "char"
      | ML_Lex.String quoted => if quoted then "string-quoted" else "string-raw" | ML_Lex.Space => "space" | ML_Lex.Comment _ => "comment"
      | ML_Lex.Error _ => error "ML lexer error" | ML_Lex.EOF => "eof");
    val chars = Vector.fromList (Symbol.explode text);
    val tokens = ML_Lex.read_text {check_strings = false} (text, Position.start);
    fun item (Antiquote.Text t) =
          let
            val kind = ML_Lex.kind_of t;
            val _ = (case kind of ML_Lex.Error _ => error "ML lexer error" | _ => ());
          in ((case kind of ML_Lex.Space => true | _ => false), label kind, substring_symbols chars (ML_Lex.range_of t)) end
      | item (Antiquote.Control {range, ...}) = (false, "control", substring_symbols chars range)
      | item (Antiquote.Antiq {range, ...}) = (false, "antiquote", substring_symbols chars range);
    val parts = map item tokens;
    val _ = if String.concat (map #3 parts) = text then () else error "ML source mismatch";
  in map (fn (_, kind, raw) => (kind, raw)) (filter_out #1 parts) end;
fun verify line =
  (case space_explode " " line of
     [id, mode] =>
       let val a = read (id ^ ".old"); val b = read (id ^ ".new")
       in if (if mode = "outer" then outer a = outer b else if mode = "ml" then ml a = ml b
              else error "invalid lexer mode") then () else error ("changed tokens or spans: " ^ id) end
   | _ => error "invalid comparison job");
val _ = List.app verify (File.read_lines (Path.append directory (Path.basic "jobs")));
