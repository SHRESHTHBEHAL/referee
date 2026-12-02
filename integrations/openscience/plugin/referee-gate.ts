// Referee finish gate for OpenScience 2.0.154 (global plugin, listed in the per-run config).
//
// When the lead agent answers without calling a tool, OpenScience fires `loop.before_finish`.
// If the Referee review tool has not been called since the last user message, this hook sets
// `output.message`, which keeps the loop going with that message. It does so at most MAX_BLOCKS
// times per user turn (OpenScience caps all such injections at 4 per turn; the built-in harness
// units are switched off in the run config so they do not compete). Worker (child) sessions are
// never gated. Any failure inside the hook lets the agent finish: the gate fails open.

const MAX_BLOCKS = 3
const REVIEW_SUFFIX = "referee_review" // MCP tools are exposed as <server>_<tool>

type State = { reviewed: boolean; blocks: number }

export const RefereeGate = async (input: any) => {
  const sessions = new Map<string, State>()
  const state = (id: string): State => {
    let s = sessions.get(id)
    if (!s) {
      s = { reviewed: false, blocks: 0 }
      sessions.set(id, s)
    }
    return s
  }

  async function isChild(sessionID: string): Promise<boolean> {
    try {
      const res = await input?.client?.session?.get?.({ path: { id: sessionID } })
      return Boolean(res?.data?.parentID)
    } catch {
      return false
    }
  }

  const directory: string = input?.directory ?? process.cwd()

  return {
    async "chat.message"(info: any, output: any) {
      try {
        // A new real user message starts a new turn: the agent must review again.
        const synthetic = (output?.parts ?? []).every((p: any) => p?.synthetic === true)
        if (info?.sessionID && !synthetic) sessions.set(info.sessionID, { reviewed: false, blocks: 0 })
      } catch {}
    },

    async "tool.execute.after"(info: any, _result: any) {
      try {
        if (typeof info?.tool === "string" && info.tool.endsWith(REVIEW_SUFFIX) && info.sessionID) {
          state(info.sessionID).reviewed = true
        }
      } catch {}
    },

    async "loop.before_finish"(info: any, output: any) {
      try {
        if (output?.message || !info?.sessionID) return
        const s = state(info.sessionID)
        if (s.reviewed || s.blocks >= MAX_BLOCKS) return
        if (await isChild(info.sessionID)) return
        s.blocks++
        output.message = [
          "Do not report yet. First call the Referee review tool (MCP server `referee`, tool name ending in",
          `\`${REVIEW_SUFFIX}\`) with workdir="${directory}" and draft_json set to your draft answer as JSON`,
          "(keys: answers, issues, abstain, confidence, notes). Then follow the instruction it returns and give",
          "your final answer in the required JSON format.",
        ].join(" ")
      } catch {}
    },
  }
}

export default RefereeGate
