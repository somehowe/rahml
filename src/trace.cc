module rahml;

import <ostream>;
import <cstddef>;
import <span>;
import <string>;
import <vector>;

namespace rahml {

// one line per node, for a = x * x where x = 3
// #0 leaf data=3 grad=6
// #1 mul data=9 grad=1 <- #0 #0
void TextRenderer::render(std::ostream &out,
                          std::span<const TraceNode> nodes) const {
    // go through all the tracenodes and display the data
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto &curr = nodes[i];

        out << '#' << i << ' ' << curr.op
            << " data=" << curr.data
            << " grad=" << curr.grad;

        if (!curr.inputs.empty()) out << " <-";

        for (auto id : curr.inputs) {
            out << " #" << id;
        }

        out << '\n';
    }
}

// generate a Graphviz DOT graph, for a = x * x where x = 3
// n0 [label="#0 leaf\ndata=3  grad=6"];
// n1 [label="#1 mul\ndata=9  grad=1", fillcolor=honeydew];
// n0 -> n1 [label="left"];
// n0 -> n1 [label="right"];
void DotRenderer::render(std::ostream &out,
                         std::span<const TraceNode> nodes) const {
    out << "digraph ComputationGraph {\n" // directed graph
        << "    rankdir=BT;\n" // bottom to top
        << "    node [shape=box, style=\"rounded,filled\", fillcolor=aliceblue];\n"
        << "    edge [fontsize=10];\n";
    
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto &curr = nodes[i];
        const auto &inputs = curr.inputs;

        out << "    n" << i
            << " [label=\"#" << i << ' ' << curr.op
            << "\\ndata=" << curr.data
            << "  grad=" << curr.grad << '"';

        // is this the final result?
        if (i + 1 == nodes.size()) {
            out << ", fillcolor=honeydew";
        } else if (!curr.tracks_grad) {
            out << ", fillcolor=gray95"; // doesn't track grads
        }

        out << "];\n";

        // what created it have the things that created point to our current
        for (std::size_t j = 0; j < inputs.size(); ++j) {
            out << "    n" << inputs[j] << " -> n" << i;

            if (inputs.size() == 2) {
                out << (j == 0 ? " [label=\"left\"]"
                               : " [label=\"right\"]");
            }

            out << ";\n";
        }
    }

    out << "}\n";
}

} // namespace rahml