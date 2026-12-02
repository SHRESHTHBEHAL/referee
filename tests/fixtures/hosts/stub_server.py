"""Referee MCP server for host tests: the real server with `referee.review.review` replaced by a stub
that withholds on any directory containing `flawed.marker`, and passes otherwise."""
import sys
from pathlib import Path

import referee.review
from referee import mcp_server
from referee.types import Finding, Usage, Verdict


def stub_review(task, draft, *, llm, mode, out_dir=None):
    if (Path(task.workdir) / "flawed.marker").exists():
        f = Finding("corrupt_input", "samples.csv row 9 mass_g='4O.12'", "def check():\n    return True\n",
                    None, None, "validator")
        return Verdict("withhold", [f], [], [], [], None, Usage(input_tokens=50, output_tokens=10, calls=1))
    return Verdict("pass", [], [], [], [], None, Usage(calls=1))


referee.review.review = stub_review
if __name__ == "__main__":
    mcp_server.main(["--llm", "mock", *sys.argv[1:]])
