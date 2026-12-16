import type { ResponseMode } from "./ollama.ts";

export interface HistoryTurn {
  role: string;
  content: string;
}

export interface PreviousJobInfo {
  id?: string;
  kind?: string;
  status?: string;
  mode?: ResponseMode | string;
  error_code?: string | null;
}

export interface RoutingInput {
  message: string;
  history?: HistoryTurn[];
  kind?: "chat" | "retry" | "continue" | "summary" | string;
  hasAttachment?: boolean;
  hasKnowledge?: boolean;
  projectName?: string | null;
  previousJob?: PreviousJobInfo | null;
  requestedEffort?: unknown;
}

export interface RoutingDecision {
  mode: ResponseMode;
  think: boolean;
  numPredict: number;
  confidence: number;
  complexityScore: number;
  escalated: boolean;
  escalationReason: string | null;
  signals: string[];
  fallbackReason: string | null;
}

const MODE_PARAMS: Record<ResponseMode, { think: boolean; numPredict: number }> = {
  fast: { think: false, numPredict: 480 },
  standard: { think: true, numPredict: 680 },
  deep: { think: true, numPredict: 720 },
};

function stripInlineAttachment(raw: string): { prompt: string; hasInlineFile: boolean; fileLength: number } {
  const marker = raw.indexOf("\n\nFile: ");
  if (marker >= 0) {
    return {
      prompt: raw.slice(0, marker).trim(),
      hasInlineFile: true,
      fileLength: raw.length - marker,
    };
  }
  if (raw.startsWith("File: ")) {
    const firstBreak = raw.indexOf("\n");
    return {
      prompt: firstBreak >= 0 ? raw.slice(0, firstBreak).trim() : raw.trim(),
      hasInlineFile: true,
      fileLength: raw.length,
    };
  }
  return { prompt: raw.trim(), hasInlineFile: false, fileLength: 0 };
}

function stripPoliteWrapper(text: string): string {
  return text
    .replace(/^(?:hello|hi|hey|greetings|good\s+(?:morning|afternoon|evening)|vanakkam|வணக்கம்)[!,.\s]+/i, "")
    .replace(/^(?:hope you(?:'re| are)[^.!?]*[.!?]\s*)/i, "")
    .replace(/^(?:could you please|would you please|can you please|please|kindly)\s+/i, "")
    .replace(/[\s,.!]*(?:thank you(?:\s+so\s+much)?|thanks(?:\s+a\s+lot)?|please)[.!?\s]*$/i, "")
    .trim();
}

function detectFollowUp(text: string): "none" | "continue" | "escalate" {
  const cleaned = text.trim().toLowerCase().replace(/[.!?]+$/g, "");
  if (!cleaned || cleaned.length > 96) return "none";

  const escalatePatterns = [
    /^(?:explain\s+further|go\s+deeper|elaborate(?:\s+on\s+that)?|more\s+details?|tell\s+me\s+more)$/,
    /^(?:why|how|how\s+does\s+that\s+work|prove\s+it|prove\s+that|verify(?:\s+that)?|double\s+check)$/,
    /^(?:fix\s+this|fix\s+it|still\s+failing|still\s+broken|not\s+working|doesn'?t\s+work|it\s+failed)$/,
    /^(?:what\s+about\s+edge\s+cases|check\s+edge\s+cases|optimize\s+this|make\s+it\s+faster)$/,
    /^(?:இன்னும்\s+விளக்கு|விளக்கமாக|சரி\s+செய்|ஏன்)$/,
  ];
  for (const p of escalatePatterns) {
    if (p.test(cleaned)) return "escalate";
  }

  const continuePatterns = [
    /^(?:continue|go\s+on|keep\s+going|proceed|finish(?:\s+that)?|next|more)$/,
    /^(?:தொடரவும்|மேலும்)$/,
  ];
  for (const p of continuePatterns) {
    if (p.test(cleaned)) return "continue";
  }
  return "none";
}

function escalateMode(mode: ResponseMode): ResponseMode {
  if (mode === "fast") return "standard";
  return "deep";
}

function classifyStandalone(
  rawPrompt: string,
  hasAttachment: boolean,
  hasKnowledge: boolean,
  projectName: string | null | undefined,
): RoutingDecision {
  const { prompt, hasInlineFile, fileLength } = stripInlineAttachment(rawPrompt);
  const attached = hasAttachment || hasInlineFile;
  const unwrapped = stripPoliteWrapper(prompt);
  const effective = unwrapped || prompt;
  const lower = effective.toLowerCase();

  let fastScore = 0;
  let standardScore = 0;
  let deepScore = 0;
  const signals: string[] = [];

  // 1. Pure conversational greeting / acknowledgement (even with polite padding).
  const pureGreeting = /^(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you(?:\s+doing)?|what'?s\s+up|thanks|thank\s+you(?:\s+so\s+much)?|ok|okay|got\s+it|cool|bye|goodbye|see\s+you|வணக்கம்|நன்றி|எப்படி\s+இருக்கிறீர்கள்)[!.,?\s]*$/i;
  if (pureGreeting.test(prompt) || (effective.length <= 36 && pureGreeting.test(effective))) {
    fastScore += 3.6;
    signals.push("social_greeting");
  }

  // 2. Pure basic arithmetic (e.g. "What is 17 + 25?", "17+25", "Calculate 12 * 8").
  const basicArithmetic = /^(?:what\s+is|what'?s|calculate|compute|evaluate|find)?\s*[-+]?\d+(?:\.\d+)?\s*(?:[+\-*/×÷^%]\s*[-+]?\d+(?:\.\d+)?\s*){1,3}[?.\s]*$/i;
  const simplePercent = /^(?:what\s+is|what'?s|calculate)?\s*\d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?[?.\s]*$/i;
  if (basicArithmetic.test(lower) || simplePercent.test(lower)) {
    fastScore += 3.5;
    signals.push("basic_arithmetic");
  }

  // 3. Short translation or grammar/spelling correction (even inside polite wrapper).
  const isTranslation = /\b(?:translate|translation|how\s+do\s+you\s+say|in\s+(?:tamil|english|spanish|french|german|hindi|japanese|chinese))\b/i.test(lower)
    || /(?:தமிழில்\s*(?:மொழிபெயர்|சொல்லு)|மொழிபெயர்க்கவும்)/.test(effective);
  const isGrammarFix = /\b(?:(?:fix|correct|check|proofread)\s+(?:(?:\w+\s+){0,3})?(?:grammar|spelling|punctuation|typos?|mistakes?)|proofread)\b/i.test(lower);
  if (isTranslation && effective.length <= 280) {
    fastScore += 3.2;
    signals.push("short_translation");
  }
  if (isGrammarFix && effective.length <= 600) {
    fastScore += 2.8;
    signals.push("grammar_fix");
  }

  // 4. Deep reasoning: mathematical proofs, advanced math, logic, distributed systems, debugging, architecture.
  const mathProofSignal = /\b(?:proof|prove|disprove|theorem|lemma|corollary|induction|contradiction|irrational|eigenvalue|eigenvector|calculus|integral|differential\s+equation|asymptotic|big[- ]o|recurrence|combinatorics|linear\s+programming|convex\s+optimization|bayesian\s+inference)\b/i.test(lower)
    || /(?:நிரூபிக்க|நிரூபணம்|தேற்றம்)/.test(effective)
    || /[∀∃⇒⇔∑∫√≠≤≥∈∉⊆]/.test(effective);
  if (mathProofSignal) {
    deepScore += 3.6;
    signals.push("math_proof_or_advanced");
  }

  const distributedDebugSignal = /\b(?:distributed\s+system|concurrency|concurrent|race\s+condition|deadlock|livelock|starvation|lock[- ]free|wait[- ]free|consensus|raft|paxos|byzantine|cap\s+theorem|eventual\s+consistency|split[- ]brain|memory\s+leak|heap\s+corruption|segfault|undefined\s+behavior|root\s+cause|production\s+(?:incident|outage|failure)|debug\s+(?:a|an|the)?\s*(?:distributed|concurrent|multi[- ]threaded|async|memory|network|database))\b/i.test(lower)
    || /(?:பரவலாக்கப்பட்ட|concurrency|டெட்லாக்)/.test(effective);
  if (distributedDebugSignal) {
    deepScore += 3.8;
    signals.push("complex_debugging_or_concurrency");
  }

  const architectureSignal = /\b(?:design\s+(?:a|an|the)?\s*(?:scalable|distributed|multi[- ]tenant|high[- ]availability|fault[- ]tolerant|resilient|real[- ]time|production|enterprise)|system\s+design|software\s+architecture|multi[- ]tenant|microservices|sharding|consistent\s+hashing|backpressure|idempotency|zero[- ]downtime|threat\s+model|security\s+architecture)\b/i.test(lower)
    || /(?:கட்டமைப்பு|மல்டி[- ]டெனன்ட்)/.test(effective);
  if (architectureSignal) {
    deepScore += 3.7;
    signals.push("system_architecture");
  }

  const multiStepLogicSignal = /\b(?:multi[- ]step|logical\s+(?:puzzle|deduction|fallacy|equivalence)|formal\s+verification|invariant|state\s+machine|trade[- ]?offs?|evaluate\s+alternatives|research\s+synthesis|synthesize\s+findings|contradictions|decision\s+matrix)\b/i.test(lower)
    || /(?:படிப்படியாக|ஆழமாக)/.test(effective);
  if (multiStepLogicSignal) {
    deepScore += 2.3;
    signals.push("multi_step_synthesis");
  }

  const explicitDepthVerb = /\b(?:analyze|audit|architect|optimize|verify|rigorous|comprehensive|thorough|edge\s+cases|failure\s+modes)\b/i.test(lower);
  if (explicitDepthVerb) {
    deepScore += 1.4;
    signals.push("analytical_depth");
  }

  // Structural constraint density (not raw character length).
  const questionMarks = (effective.match(/\?/g) || []).length;
  const listItems = (effective.match(/(?:^|\n)\s*(?:\d+\.|[-*])\s+\S/g) || []).length;
  const constraintMarkers = (lower.match(/\b(?:must|should|constraint|require|without|assuming|given\s+that|whereas|however|trade[- ]?off)\b/g) || []).length;
  if (questionMarks >= 3 || listItems >= 3 || constraintMarkers >= 2) {
    deepScore += 1.7;
    signals.push("multi_constraint_structure");
  }

  // 5. Standard reasoning: explanations, comparisons, general programming, intermediate word math, summarization.
  const comparisonSignal = /\b(?:difference\s+between|differences\s+between|compare|comparison|pros\s+and\s+cons|versus|\bvs\.?\b)\b/i.test(lower)
    || /வேறுபாடு/.test(effective);
  if (comparisonSignal) {
    standardScore += 3.0;
    signals.push("comparison");
  }

  const conceptExplainSignal = /\b(?:explain|how\s+does|how\s+do|why\s+does|why\s+do|overview\s+of|what\s+is\s+(?:artificial\s+intelligence|machine\s+learning|deep\s+learning|neural\s+network|quantum|blockchain|kubernetes|docker|cloud|database|api|http|tcp|oauth|recursion|polymorphism))\b/i.test(lower)
    || /(?:விளக்குக|விளக்கம்|என்றால்\s+என்ன)/.test(effective);
  if (conceptExplainSignal) {
    standardScore += 2.9;
    signals.push("concept_explanation");
  }

  const generalCodeSignal = /\b(?:write\s+(?:a|an)?\s*(?:python|javascript|typescript|js|ts|sql|java|c\+\+|go|rust|bash)?\s*(?:program|script|function|query|class|code|snippet)|implement\s+(?:a|an)?\s*(?:function|algorithm|sort|search|api)|sort\s+numbers|regex\s+for|sql\s+query)\b/i.test(lower)
    || /(?:நிரல்\s+எழுதுக|குறியீடு)/.test(effective);
  if (generalCodeSignal) {
    standardScore += 2.9;
    signals.push("general_programming");
  }

  const contentSummarySignal = /\b(?:summarize|summary|write\s+(?:an?|the)\s*(?:email|draft|essay|article|blog|report|outline|story|poem)|create\s+a\s+plan|brainstorm)\b/i.test(lower);
  if (contentSummarySignal) {
    standardScore += 2.7;
    signals.push("content_or_summary");
  }

  const intermediateWordMath = /\b(?:how\s+many|at\s+the\s+same\s+rate|ratio|proportion|percentage|average|speed|distance|interest|solve\s+for|equation|probability\s+of)\b/i.test(lower);
  if (intermediateWordMath && !basicArithmetic.test(lower)) {
    standardScore += 2.7;
    signals.push("intermediate_math");
  }

  // 6. Simple factual lookup / definition (when no explanation/comparison/proof/code dominates).
  const simpleFactual = /^(?:what\s+is|what'?s|who\s+(?:is|was|invented|wrote)|when\s+(?:was|did)|where\s+is|define|meaning\s+of|what\s+does\s+.{1,30}\s+stand\s+for)\b/i.test(lower);
  if (simpleFactual && !conceptExplainSignal && !comparisonSignal && !mathProofSignal && !distributedDebugSignal && !architectureSignal && effective.length <= 120) {
    fastScore += 2.5;
    signals.push("simple_factual_lookup");
  }

  // Explicit brevity cue (only applies if no deep problem requires rigor).
  const brevityCue = /\b(?:just\s+the\s+answer|only\s+the\s+answer|one\s+word|reply\s+with(?:\s+just)?|in\s+one\s+sentence|briefly|tl;?dr)\b/i.test(lower)
    || /சுருக்கமாக/.test(effective);
  if (brevityCue && deepScore < 2.5) {
    fastScore += 1.6;
    signals.push("brevity_cue");
  }

  // 7. Attachment, knowledge-base, and project context signals.
  if (attached) {
    if (explicitDepthVerb || multiStepLogicSignal || fileLength > 4000) {
      deepScore += 1.9;
      signals.push("complex_attachment_analysis");
    } else if (fastScore < 2.5) {
      standardScore += 1.6;
      signals.push("attachment_context");
    } else {
      // e.g. "What is the codename in this short file?" -> allow standard if substantive
      standardScore += 1.2;
      signals.push("attachment_lookup");
    }
  }
  if (hasKnowledge && explicitDepthVerb) {
    deepScore += 1.0;
    signals.push("knowledge_synthesis");
  }
  if (projectName && /architect|design|debug|spec|plan/i.test(lower)) {
    deepScore += 0.5;
    signals.push("project_context");
  }

  // Prevent greetings or brevity cues from suppressing strong complex requests.
  if (deepScore >= 3.0) {
    fastScore = Math.max(0, fastScore - 2.0);
  }

  const ranked: Array<{ mode: ResponseMode; score: number }> = [
    { mode: "fast", score: fastScore },
    { mode: "standard", score: standardScore },
    { mode: "deep", score: deepScore },
  ].sort((a, b) => b.score - a.score);

  const top = ranked[0];
  const second = ranked[1];
  const margin = top.score - second.score;

  // Compute confidence in [0.35 .. 0.98].
  let confidence: number;
  if (top.score < 1.2) {
    confidence = 0.42;
  } else {
    confidence = Math.min(0.98, Math.max(0.4, 0.52 + Math.min(0.28, top.score * 0.08) + Math.min(0.2, margin * 0.14)));
  }

  let selectedMode = top.mode;
  let fallbackReason: string | null = null;

  // Low-confidence safety rule: fall back to Standard mode when confidence is insufficient.
  if (confidence < 0.62 || top.score < 1.5) {
    selectedMode = "standard";
    fallbackReason = "low_confidence";
    signals.push("fallback_standard");
  }

  const complexityScore = Math.round(
    Math.min(100, Math.max(5, (deepScore * 22 + standardScore * 14 - fastScore * 8) + (attached ? 15 : 0))),
  );

  return {
    mode: selectedMode,
    ...MODE_PARAMS[selectedMode],
    confidence: Number(confidence.toFixed(2)),
    complexityScore,
    escalated: false,
    escalationReason: null,
    signals,
    fallbackReason,
  };
}

export function routeReasoning(input: RoutingInput): RoutingDecision {
  const kind = input.kind || "chat";
  const history = Array.isArray(input.history) ? input.history : [];
  const hasKnowledge = Boolean(input.hasKnowledge);
  const hasAttachment = Boolean(input.hasAttachment);

  if (kind === "summary") {
    return {
      mode: "standard",
      ...MODE_PARAMS.standard,
      confidence: 0.92,
      complexityScore: 45,
      escalated: false,
      escalationReason: null,
      signals: ["conversation_summary"],
      fallbackReason: null,
    };
  }

  if (kind === "continue") {
    return {
      mode: "standard",
      think: false,
      numPredict: 660,
      confidence: 0.96,
      complexityScore: 50,
      escalated: false,
      escalationReason: null,
      signals: ["continuation_pass"],
      fallbackReason: null,
    };
  }

  // Explicit text-chat overrides use only the three existing supported modes.
  // Summary and continuation retain their own settings.
  const manualMode: ResponseMode | null =
    input.requestedEffort === "low" ? "fast" :
    input.requestedEffort === "medium" ? "standard" :
    input.requestedEffort === "high" ? "deep" : null;
  if (manualMode && (kind === "chat" || kind === "retry")) {
    const automatic = routeReasoning({ ...input, requestedEffort: "auto" });
    return {
      ...automatic,
      mode: manualMode,
      ...MODE_PARAMS[manualMode],
      escalated: false,
      escalationReason: null,
      fallbackReason: null,
      signals: ["manual_effort", ...automatic.signals],
    };
  }

  // On retry, re-evaluate the last user prompt from history when message is omitted.
  let targetMessage = (input.message || "").trim();
  if (!targetMessage && kind === "retry") {
    const lastUser = [...history].reverse().find((m) => m.role === "user");
    targetMessage = (lastUser?.content || "").trim();
  }

  const followUp = detectFollowUp(targetMessage);
  if (followUp !== "none" && history.length > 0) {
    let priorMode: ResponseMode = "standard";
    const prevRaw = input.previousJob?.mode;
    if (prevRaw === "fast" || prevRaw === "standard" || prevRaw === "deep") {
      priorMode = prevRaw;
    } else {
      const priorUser = [...history].reverse().find((m) => m.role === "user")?.content || "";
      if (priorUser) {
        priorMode = classifyStandalone(priorUser, false, hasKnowledge, input.projectName).mode;
      }
    }

    if (followUp === "escalate") {
      const escalatedMode = escalateMode(priorMode);
      return {
        mode: escalatedMode,
        ...MODE_PARAMS[escalatedMode],
        confidence: 0.86,
        complexityScore: escalatedMode === "deep" ? 80 : 55,
        escalated: escalatedMode !== priorMode,
        escalationReason: "followup_escalate",
        signals: ["followup_escalate", `from_${priorMode}`],
        fallbackReason: null,
      };
    }

    return {
      mode: priorMode,
      ...MODE_PARAMS[priorMode],
      confidence: 0.84,
      complexityScore: priorMode === "deep" ? 75 : priorMode === "fast" ? 15 : 45,
      escalated: false,
      escalationReason: null,
      signals: ["followup_continue", `inherited_${priorMode}`],
      fallbackReason: null,
    };
  }

  const base = classifyStandalone(targetMessage, hasAttachment, hasKnowledge, input.projectName);

  // Bounded adaptive escalation on explicit retry / validation failure (never infinite loops).
  if (kind === "retry" && input.previousJob) {
    const prev = input.previousJob;
    const prevMode: ResponseMode = (prev.mode === "fast" || prev.mode === "standard" || prev.mode === "deep")
      ? prev.mode
      : base.mode;
    const errCode = prev.error_code || null;

    if (prev.status === "failed" && errCode !== "cancelled" && errCode !== "tunnel_offline" && errCode !== "timeout" && errCode !== "token_budget_exhausted") {
      const next = escalateMode(prevMode);
      return {
        ...base,
        mode: next,
        ...MODE_PARAMS[next],
        escalated: next !== prevMode,
        escalationReason: errCode ? `retry_after_${errCode}` : "retry_after_failure",
        signals: [...base.signals, "retry_escalated"],
      };
    }
    if (prev.status === "done" && prevMode === "fast") {
      return {
        ...base,
        mode: "standard",
        ...MODE_PARAMS.standard,
        escalated: true,
        escalationReason: "regenerate_upgrade",
        signals: [...base.signals, "retry_escalated"],
      };
    }
    if (prev.status === "done" && prevMode === "standard" && base.complexityScore >= 40) {
      return {
        ...base,
        mode: "deep",
        ...MODE_PARAMS.deep,
        escalated: true,
        escalationReason: "regenerate_deep_upgrade",
        signals: [...base.signals, "retry_escalated"],
      };
    }
    if (errCode === "timeout") {
      // Guard against repeat timeout loops while maintaining quality.
      const safeMode: ResponseMode = base.mode === "fast" ? "fast" : "standard";
      return {
        ...base,
        mode: safeMode,
        ...MODE_PARAMS[safeMode],
        escalated: false,
        escalationReason: "timeout_guard",
        signals: [...base.signals, "timeout_guard"],
      };
    }
  }

  return base;
}
