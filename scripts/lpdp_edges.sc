import flatgraph.Accessors
import io.shiftleft.codepropertygraph.cpgloading.CpgLoader
import io.shiftleft.semanticcpg.language.*
import java.io.PrintWriter
import java.nio.file.Paths

@main def main(graph: String, output: String): Unit = {
  val g = CpgLoader.load(graph)
  val writer = new PrintWriter(output)
  try {
    val methods = g.method
      .filter(m => !m.isExternal && m.name != "<global>" && m.lineNumber.nonEmpty)
      .l.groupBy(m => Paths.get(m.filename).getFileName.toString)
    val synthetic = Set("METHOD", "METHOD_RETURN", "METHOD_PARAMETER_OUT", "BLOCK")
    for ((file, defs) <- methods if defs.size == 1) {
      val method = defs.head
      val nodes = method.ast.filterNot(n => synthetic.contains(n.label)).l
      val lines = nodes.flatMap(n => n.lineNumber.filter(_ > 0).map(n.id() -> _)).toMap
      writer.println(s"${file}\tLINES\t${lines.values.toSet.toList.sorted.mkString(",")}")
      for (node <- nodes; from <- lines.get(node.id());
           edge <- Accessors.getEdgesOut(node);
           if edge.label == "CDG" || edge.label == "REACHING_DEF";
           to <- lines.get(edge.dst.id()); if from != to) {
        writer.println(s"${file}\t${edge.label}\t${from}\t${to}")
      }
    }
    if (writer.checkError()) throw new java.io.IOException("Cannot write dependency targets")
  } finally {
    writer.close()
    g.close()
  }
}
