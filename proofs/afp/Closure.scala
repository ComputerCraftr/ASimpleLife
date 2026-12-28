// Native session ownership and import closure for the AFP coverage gate.
import isabelle.*
import java.nio.file.{Files, Paths}
import scala.language.unsafeNulls

object Afp_Closure {
  def main(args: Array[String]): Unit = {
    if (args.length < 5) error("usage: Closure.scala OUTPUT DIR_COUNT SESSION_COUNT DIR... SESSION ROOT...")
    val output = Path.explode(args(0))
    val dirCount = args(1).toInt
    val sessionCount = args(2).toInt
    if (dirCount < 1 || sessionCount < 1 || dirCount > 32 || sessionCount > 32 ||
        args.length != 3 + dirCount + 2 * sessionCount) error("invalid session inputs")
    val dirs = args.slice(3, 3 + dirCount).toList.map(Path.explode)
    val entries = args.drop(3 + dirCount).grouped(2).map { pair =>
      (pair(0), Paths.get(pair(1)).toRealPath())
    }.toList
    if (entries.exists(_._1.isEmpty) || entries.map(_._1).distinct.size != entries.size)
      error("empty or duplicate session")
    val sessions = entries.map(_._1)
    val selection = Sessions.load_structure(Options.init(), dirs = dirs)
      .selection(Sessions.Selection(sessions = sessions))
    val bases = Sessions.deps(selection).check_errors
    val all = entries.map { case (session, expectedRoot) =>
      val info = selection(session)
      if (info.dir.file.toPath.toRealPath() != expectedRoot) error("session root mismatch: " + session)
      val parent = info.parent.getOrElse(error("session parent required: " + session))
      val background = Sessions.Background(base = bases(parent), sessions_structure = selection)
      val deps = new Resources(background, background, Logger.none).build_dependencies(info).check_errors
      val nodes = deps.theories.filter(n => selection.theory_qualifier(n) == session)
      val loads = scala.collection.mutable.ListBuffer.empty[JSON.T]
      val pairs = nodes.map { n =>
        val file = n.path.file.toPath.toRealPath()
        if (!file.startsWith(expectedRoot) || !Files.isRegularFile(file) || Files.isSymbolicLink(n.path.file.toPath))
          error("unsafe theory source: " + file)
        for (span <- deps.get_syntax(n).parse_spans(Files.readString(file))) {
          span.kind match {
            case command: Command_Span.Command_Span if command.name == "rust_file" =>
              val tokens = span.content.filter(_.is_proper)
              tokens match {
                case List(cmd, path, digest) if cmd.is_command("rust_file") && path.is_string && digest.is_string =>
                  val relative = path.content
                  if (!relative.startsWith("sources/") || relative.contains("..") || relative.contains("\\") ||
                      !digest.content.matches("[0-9a-f]{64}")) error("invalid rust_file declaration")
                  val target = file.getParent.resolve(relative).normalize()
                  if (Files.isSymbolicLink(target) || !target.toRealPath().startsWith(expectedRoot) ||
                      !Files.isRegularFile(target)) error("unsafe rust_file source")
                  loads += JSON.Object("path" -> target.toRealPath().toString, "sha256" -> digest.content)
                case _ => error("unsupported rust_file declaration")
              }
            case _ => ()
          }
        }
        (n.theory, file.toString)
      }
      if (pairs.isEmpty || pairs.map(_._1).distinct.size != pairs.size || pairs.map(_._2).distinct.size != pairs.size ||
          pairs.exists(pair => !pair._1.startsWith(session + "."))) error("empty or ambiguous session closure: " + session)
      JSON.Object("session" -> session, "root" -> expectedRoot.toString,
        "theories" -> pairs.sortBy(_._1).map { case (name, path) =>
          JSON.Object("name" -> name, "path" -> path)
        }, "loads" -> loads.toList)
    }
    File.write(output, JSON.Format(JSON.Object("schema" -> "afp-native-closure-v1", "sessions" -> all)))
  }
}
