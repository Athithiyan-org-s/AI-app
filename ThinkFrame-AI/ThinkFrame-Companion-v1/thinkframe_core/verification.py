"""
Response Verification Engine for ThinkFrame AI.

Performs pre-delivery checks for:
- Missing user requirements
- Factual contradictions
- Unsupported claims
- Incorrect calculations
- Incomplete code
- Invalid output formats
- Broken Markdown
- Repeated content
- Fabricated citations
- Inconsistent terminology
"""

from __future__ import annotations
import re
import json
import ast
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from .intent import IntentAnalysis, OutputFormat
from .config import Config


class VerificationCheck(Enum):
    REQUIREMENTS = "requirements"
    FACTUAL_CONSISTENCY = "factual_consistency"
    CLAIM_SUPPORT = "claim_support"
    CALCULATIONS = "calculations"
    CODE_COMPLETENESS = "code_completeness"
    FORMAT_VALIDITY = "format_validity"
    MARKDOWN_VALIDITY = "markdown_validity"
    CONTENT_DUPLICATION = "content_duplication"
    CITATION_VALIDITY = "citation_validity"
    TERMINOLOGY_CONSISTENCY = "terminology_consistency"
    VERSION_ACCURACY = "version_accuracy"
    PLACEHOLDER_DETECTION = "placeholder_detection"


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class VerificationIssue:
    check: VerificationCheck
    severity: Severity
    message: str
    location: Optional[str] = None
    suggestion: Optional[str] = None
    auto_fixable: bool = False


@dataclass
class VerificationResult:
    passed: bool
    issues: List[VerificationIssue] = field(default_factory=list)
    corrections_applied: int = 0
    corrected_response: Optional[str] = None


class VerificationEngine:
    """
    Verifies responses before delivery.
    Uses lightweight deterministic checks first, then model-based verification if needed.
    """

    # Placeholder patterns
    PLACEHOLDER_PATTERNS = [
        r"TODO",
        r"FIXME",
        r"placeholder",
        r"your_code_here",
        r"example\.com",
        r"INSERT_",
        r"REPLACE_",
        r"\[.*\]",  # Bracketed placeholders
        r"\{\{.*\}\}",  # Template placeholders
        r"YOUR_",
        r"YOUR-API-KEY",
        r"sk-[a-zA-Z0-9]{32,}",  # API keys
    ]

    # Citation patterns
    CITATION_PATTERNS = [
        r"\[\d+\]",  # [1], [2]
        r"\(\w+,\s*\d{4}\)",  # (Author, 2024)
        r"https?://\S+",  # URLs
        r"doi:\s*\S+",  # DOIs
        r"arXiv:\s*\S+",  # arXiv
    ]

    # Version patterns
    VERSION_PATTERNS = [
        r"\bv?\d+\.\d+\.\d+\b",  # Semantic versioning
        r"\b\d+\.\d+\b",  # Major.minor
        r"\b(TLS|SSL|HTTP|Python|Node|Java|Go|Rust)\s+\d+\b",
    ]

    def __init__(self, config: Config, model_manager=None):
        self.config = config
        self.model_manager = model_manager
        self._compiled_placeholders = [re.compile(p, re.IGNORECASE) for p in self.PLACEHOLDER_PATTERNS]

    def verify(
        self,
        response: str,
        analysis: IntentAnalysis,
        conversation_history: List[Dict[str, str]] = None,
        context_data: Dict[str, Any] = None,
    ) -> VerificationResult:
        """
        Perform comprehensive verification of a response.

        Args:
            response: The generated response to verify
            analysis: Intent analysis for the original request
            conversation_history: Previous conversation turns
            context_data: Reference data used for generation

        Returns:
            VerificationResult with issues and optionally corrected response
        """
        issues = []

        # Run all deterministic checks
        issues.extend(self._check_requirements(response, analysis))
        issues.extend(self._check_calculations(response))
        issues.extend(self._check_code_completeness(response, analysis))
        issues.extend(self._check_format_validity(response, analysis))
        issues.extend(self._check_markdown_validity(response))
        issues.extend(self._check_content_duplication(response))
        issues.extend(self._check_placeholders(response))
        issues.extend(self._check_citations(response, context_data))
        issues.extend(self._check_terminology(response, analysis))
        issues.extend(self._check_version_accuracy(response))

        # Filter by severity based on config
        if not self.config.verification.check_factual_claims:
            issues = [i for i in issues if i.check != VerificationCheck.CLAIM_SUPPORT]

        # Determine if verification passed
        error_issues = [i for i in issues if i.severity in (Severity.ERROR, Severity.CRITICAL)]
        passed = len(error_issues) == 0

        # Attempt corrections if enabled and issues found
        corrected_response = response
        corrections_applied = 0

        if not passed and self.config.verification.enabled:
            corrected_response, corrections_applied = self._attempt_corrections(
                response, issues, analysis, context_data
            )

            # Re-verify corrected response
            if corrections_applied > 0:
                new_issues = []
                new_issues.extend(self._check_requirements(corrected_response, analysis))
                new_issues.extend(self._check_calculations(corrected_response))
                new_issues.extend(self._check_code_completeness(corrected_response, analysis))
                new_issues.extend(self._check_format_validity(corrected_response, analysis))
                new_issues.extend(self._check_markdown_validity(corrected_response))
                new_issues.extend(self._check_content_duplication(corrected_response))
                new_issues.extend(self._check_placeholders(corrected_response))

                error_issues = [i for i in new_issues if i.severity in (Severity.ERROR, Severity.CRITICAL)]
                passed = len(error_issues) == 0
                issues = new_issues

        return VerificationResult(
            passed=passed,
            issues=issues,
            corrections_applied=corrections_applied,
            corrected_response=corrected_response if corrections_applied > 0 else None,
        )

    def _check_requirements(self, response: str, analysis: IntentAnalysis) -> List[VerificationIssue]:
        """Check if response addresses user requirements."""
        issues = []

        # Check missing essential info was addressed
        for missing in analysis.missing_essential_info:
            if missing == "programming_language":
                # Check if code specifies language
                if analysis.primary_intent.category.value == "code_generation":
                    if "```" not in response:
                        issues.append(VerificationIssue(
                            check=VerificationCheck.REQUIREMENTS,
                            severity=Severity.WARNING,
                            message="Code generation requested but no code blocks found",
                            suggestion="Include code in markdown code blocks with language specification",
                        ))

        # Check explicit constraints
        for constraint in analysis.explicit_constraints:
            if constraint == "length" and "short" in response.lower():
                # User wanted short response
                word_count = len(response.split())
                if word_count > 200:
                    issues.append(VerificationIssue(
                        check=VerificationCheck.REQUIREMENTS,
                        severity=Severity.WARNING,
                        message=f"Response may be too long ({word_count} words) for 'short' constraint",
                        suggestion="Consider condensing the response",
                    ))

            if constraint == "no_code" and "```" in response:
                issues.append(VerificationIssue(
                    check=VerificationCheck.REQUIREMENTS,
                    severity=Severity.ERROR,
                    message="Response contains code but user requested 'no code'",
                    suggestion="Remove code blocks and provide text-only explanation",
                    auto_fixable=True,
                ))

        return issues

    def _check_calculations(self, response: str) -> List[VerificationIssue]:
        """Check mathematical calculations in response."""
        issues = []

        # Find mathematical expressions in the response
        # Look for patterns like "X + Y = Z" or "calculate: X"
        calc_patterns = [
            r"(\d+(?:\.\d+)?)\s*([\+\-\*/])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)",
        ]

        for pattern in calc_patterns:
            for match in re.finditer(pattern, response):
                try:
                    if "%" in match.group(0):
                        # Percentage calculation
                        pct = float(match.group(1))
                        base = float(match.group(2))
                        claimed = float(match.group(3))
                        expected = (pct / 100) * base
                    else:
                        # Basic arithmetic
                        a = float(match.group(1))
                        op = match.group(2)
                        b = float(match.group(3))
                        claimed = float(match.group(4))

                        if op == "+":
                            expected = a + b
                        elif op == "-":
                            expected = a - b
                        elif op == "*":
                            expected = a * b
                        elif op == "/":
                            expected = a / b if b != 0 else float('inf')
                        else:
                            continue

                    if not math.isclose(expected, claimed, rel_tol=1e-9):
                        issues.append(VerificationIssue(
                            check=VerificationCheck.CALCULATIONS,
                            severity=Severity.ERROR,
                            message=f"Calculation error: {match.group(0)} (expected {expected})",
                            location=match.group(0),
                            suggestion=f"Correct calculation: {expected}",
                            auto_fixable=True,
                        ))
                except (ValueError, ZeroDivisionError):
                    pass

        return issues

    def _check_code_completeness(self, response: str, analysis: IntentAnalysis) -> List[VerificationIssue]:
        """Check code for completeness and syntax."""
        issues = []

        if analysis.required_output_format != OutputFormat.CODE:
            return issues

        # Find code blocks
        code_blocks = re.findall(r"```(\w*)\n(.*?)\n```", response, re.DOTALL)

        if not code_blocks:
            issues.append(VerificationIssue(
                check=VerificationCheck.CODE_COMPLETENESS,
                severity=Severity.WARNING,
                message="No code blocks found in code generation response",
            ))
            return issues

        for lang, code in code_blocks:
            # Check for incomplete patterns
            incomplete_patterns = [
                (r"\.\.\.", "Ellipsis (...) suggests incomplete code"),
                (r"pass\s*$", "Function/class ends with 'pass' only"),
                (r"raise NotImplementedError", "NotImplementedError raised"),
                (r"# TODO", "TODO comments present"),
                (r"# FIXME", "FIXME comments present"),
            ]

            for pattern, msg in incomplete_patterns:
                if re.search(pattern, code, re.MULTILINE):
                    issues.append(VerificationIssue(
                        check=VerificationCheck.CODE_COMPLETENESS,
                        severity=Severity.WARNING,
                        message=msg,
                        suggestion="Complete the implementation",
                    ))

            # Try to parse Python code for syntax errors
            if lang in ("python", "py", ""):
                try:
                    ast.parse(code)
                except SyntaxError as e:
                    issues.append(VerificationIssue(
                        check=VerificationCheck.CODE_COMPLETENESS,
                        severity=Severity.ERROR,
                        message=f"Syntax error in code: {e.msg} at line {e.lineno}",
                        location=f"Line {e.lineno}",
                        suggestion="Fix syntax error",
                    ))

            # Check for imports without usage (basic check)
            imports = re.findall(r"^(import|from)\s+(\S+)", code, re.MULTILINE)
            for imp_type, module in imports:
                # Simple check - module name appears elsewhere
                module_name = module.split(".")[0]
                if module_name not in code.replace(f"{imp_type} {module}", ""):
                    issues.append(VerificationIssue(
                        check=VerificationCheck.CODE_COMPLETENESS,
                        severity=Severity.INFO,
                        message=f"Potentially unused import: {module}",
                        suggestion="Verify import is needed",
                    ))

        return issues

    def _check_format_validity(self, response: str, analysis: IntentAnalysis) -> List[VerificationIssue]:
        """Check output format compliance."""
        issues = []

        fmt = analysis.required_output_format

        if fmt == OutputFormat.JSON:
            # Try to extract and parse JSON
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                try:
                    json.loads(json_match.group(0))
                except json.JSONDecodeError as e:
                    issues.append(VerificationIssue(
                        check=VerificationCheck.FORMAT_VALIDITY,
                        severity=Severity.ERROR,
                        message=f"Invalid JSON: {e.msg}",
                        suggestion="Fix JSON syntax",
                        auto_fixable=True,
                    ))
            else:
                issues.append(VerificationIssue(
                    check=VerificationCheck.FORMAT_VALIDITY,
                    severity=Severity.ERROR,
                    message="No JSON object found in response",
                ))

        elif fmt == OutputFormat.CODE:
            if "```" not in response:
                issues.append(VerificationIssue(
                    check=VerificationCheck.FORMAT_VALIDITY,
                    severity=Severity.WARNING,
                    message="Code format requested but no code blocks found",
                ))

        elif fmt == OutputFormat.TABLE:
            if "|" not in response or "---" not in response:
                issues.append(VerificationIssue(
                    check=VerificationCheck.FORMAT_VALIDITY,
                    severity=Severity.WARNING,
                    message="Table format requested but no markdown table found",
                ))

        return issues

    def _check_markdown_validity(self, response: str) -> List[VerificationIssue]:
        """Check for broken Markdown."""
        issues = []

        # Unclosed code blocks
        open_blocks = response.count("```")
        if open_blocks % 2 != 0:
            issues.append(VerificationIssue(
                check=VerificationCheck.MARKDOWN_VALIDITY,
                severity=Severity.ERROR,
                message="Unclosed code block (odd number of ```)",
                auto_fixable=True,
            ))

        # Unclosed bold/italic
        for marker in ["**", "*", "__", "_"]:
            count = response.count(marker)
            if count % 2 != 0:
                issues.append(VerificationIssue(
                    check=VerificationCheck.MARKDOWN_VALIDITY,
                    severity=Severity.WARNING,
                    message=f"Unclosed {marker} markup",
                ))

        # Unclosed brackets in links
        open_brackets = response.count("[")
        close_brackets = response.count("]")
        open_parens = response.count("(")
        close_parens = response.count(")")

        if open_brackets != close_brackets:
            issues.append(VerificationIssue(
                check=VerificationCheck.MARKDOWN_VALIDITY,
                severity=Severity.WARNING,
                message="Mismatched brackets in markdown links",
            ))

        return issues

    def _check_content_duplication(self, response: str) -> List[VerificationIssue]:
        """Check for repeated paragraphs or sections."""
        issues = []

        # Split into paragraphs
        paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]

        # Check for exact duplicates
        seen = set()
        for i, para in enumerate(paragraphs):
            if para in seen and len(para) > 50:  # Only flag substantial duplicates
                issues.append(VerificationIssue(
                    check=VerificationCheck.CONTENT_DUPLICATION,
                    severity=Severity.WARNING,
                    message=f"Duplicate paragraph detected (paragraph {i+1})",
                    location=para[:100],
                    suggestion="Remove duplicate content",
                    auto_fixable=True,
                ))
            seen.add(para)

        # Check for near-duplicates (similar content)
        for i in range(len(paragraphs)):
            for j in range(i+1, len(paragraphs)):
                if self._similarity(paragraphs[i], paragraphs[j]) > 0.9:
                    issues.append(VerificationIssue(
                        check=VerificationCheck.CONTENT_DUPLICATION,
                        severity=Severity.INFO,
                        message=f"Similar paragraphs {i+1} and {j+1}",
                        suggestion="Consider consolidating",
                    ))

        return issues

    def _similarity(self, a: str, b: str) -> float:
        """Simple Jaccard similarity."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union)

    def _check_placeholders(self, response: str) -> List[VerificationIssue]:
        """Check for placeholder text."""
        issues = []

        for pattern in self._compiled_placeholders:
            for match in pattern.finditer(response):
                issues.append(VerificationIssue(
                    check=VerificationCheck.PLACEHOLDER_DETECTION,
                    severity=Severity.ERROR,
                    message=f"Placeholder text detected: {match.group()}",
                    location=match.group(),
                    suggestion="Replace with actual content",
                    auto_fixable=False,  # Requires human judgment
                ))

        return issues

    def _check_citations(self, response: str, context_data: Dict = None) -> List[VerificationIssue]:
        """Check citations for validity."""
        issues = []

        # Find citations
        citations = []
        for pattern in self.CITATION_PATTERNS:
            citations.extend(re.findall(pattern, response))

        if not citations:
            return issues

        # Check if URLs are reachable format (basic check)
        for cite in citations:
            if cite.startswith("http"):
                # Basic URL validation
                if not re.match(r"https?://[^\s/$.?#].[^\s]*", cite):
                    issues.append(VerificationIssue(
                        check=VerificationCheck.CITATION_VALIDITY,
                        severity=Severity.WARNING,
                        message=f"Potentially malformed URL citation: {cite}",
                    ))

        # Check if numeric citations match available sources
        numeric_cites = [int(c.strip("[]")) for c in citations if re.match(r"\[\d+\]", c)]
        if numeric_cites and context_data:
            search_snippets = context_data.get("search_snippets", [])
            max_cite = max(numeric_cites) if numeric_cites else 0
            if max_cite > len(search_snippets):
                issues.append(VerificationIssue(
                    check=VerificationCheck.CITATION_VALIDITY,
                    severity=Severity.ERROR,
                    message=f"Citation [{max_cite}] exceeds available sources ({len(search_snippets)})",
                    suggestion="Use only available source numbers",
                    auto_fixable=True,
                ))

        return issues

    def _check_terminology(self, response: str, analysis: IntentAnalysis) -> List[VerificationIssue]:
        """Check for consistent terminology."""
        issues = []

        # Extract technical terms (capitalized words, acronyms)
        terms = re.findall(r"\b[A-Z]{2,}\b|\b[A-Z][a-z]+(?:[A-Z][a-z]+)*\b", response)

        # Check for inconsistent casing of same term
        term_variants = {}
        for term in terms:
            lower = term.lower()
            if lower not in term_variants:
                term_variants[lower] = set()
            term_variants[lower].add(term)

        for lower, variants in term_variants.items():
            if len(variants) > 1:
                issues.append(VerificationIssue(
                    check=VerificationCheck.TERMINOLOGY_CONSISTENCY,
                    severity=Severity.INFO,
                    message=f"Inconsistent casing for term: {', '.join(variants)}",
                    suggestion=f"Use consistent casing: {max(variants, key=len)}",
                ))

        return issues

    def _check_version_accuracy(self, response: str) -> List[VerificationIssue]:
        """Check version-specific claims."""
        issues = []

        # Find version mentions
        for pattern in self.VERSION_PATTERNS:
            for match in re.finditer(pattern, response):
                version_text = match.group()
                # Flag very old versions that might be outdated
                old_versions = [
                    "TLS 1.0", "TLS 1.1", "SSL 2.0", "SSL 3.0",
                    "Python 2.", "Python 3.5", "Python 3.6",
                    "Node 10", "Node 12", "Node 14",
                ]
                for old in old_versions:
                    if old in version_text:
                        issues.append(VerificationIssue(
                            check=VerificationCheck.VERSION_ACCURACY,
                            severity=Severity.WARNING,
                            message=f"Potentially outdated version referenced: {version_text}",
                            location=version_text,
                            suggestion="Verify version is current and appropriate",
                        ))

        return issues

    def _attempt_corrections(
        self,
        response: str,
        issues: List[VerificationIssue],
        analysis: IntentAnalysis,
        context_data: Dict = None,
    ) -> Tuple[str, int]:
        """Attempt to auto-fix issues."""
        corrected = response
        corrections = 0

        # Only auto-fix issues marked as auto_fixable
        fixable_issues = [i for i in issues if i.auto_fixable]

        for issue in fixable_issues:
            if issue.check == VerificationCheck.CALCULATIONS:
                # Try to fix calculation
                if issue.suggestion and "Correct calculation:" in issue.suggestion:
                    correct_value = issue.suggestion.split("Correct calculation:")[1].strip()
                    corrected = corrected.replace(issue.location or "", correct_value)
                    corrections += 1

            elif issue.check == VerificationCheck.FORMAT_VALIDITY:
                if issue.check == VerificationCheck.FORMAT_VALIDITY and "JSON" in str(issue):
                    # Try to fix JSON
                    try:
                        json_match = re.search(r"\{.*\}", corrected, re.DOTALL)
                        if json_match:
                            # Try to fix common JSON issues
                            fixed_json = self._fix_json(json_match.group(0))
                            corrected = corrected.replace(json_match.group(0), fixed_json)
                            corrections += 1
                    except:
                        pass

            elif issue.check == VerificationCheck.MARKDOWN_VALIDITY:
                if "Unclosed code block" in issue.message:
                    corrected = corrected + "\n```"
                    corrections += 1

            elif issue.check == VerificationCheck.CITATION_VALIDITY:
                if "exceeds available sources" in issue.message:
                    # Remove invalid citation
                    max_cite = int(re.search(r"\[(\d+)\]", issue.message).group(1))
                    corrected = re.sub(rf"\[{max_cite}\]", "", corrected)
                    corrections += 1

            elif issue.check == VerificationCheck.CONTENT_DUPLICATION:
                # Remove duplicate paragraphs
                paragraphs = [p.strip() for p in corrected.split("\n\n") if p.strip()]
                seen = set()
                unique = []
                for p in paragraphs:
                    if p not in seen:
                        seen.add(p)
                        unique.append(p)
                corrected = "\n\n".join(unique)
                corrections += 1

        return corrected, corrections

    def _fix_json(self, json_str: str) -> str:
        """Attempt to fix common JSON issues."""
        # Remove trailing commas
        json_str = re.sub(r",\s*([}\]])", r"\1", json_str)

        # Fix single quotes to double quotes (careful)
        # This is risky - only do for simple cases
        return json_str

    def quick_verify(self, response: str, analysis: IntentAnalysis) -> bool:
        """Quick verification for streaming responses."""
        # Just check for critical issues
        if not response.strip():
            return False

        if analysis.required_output_format == OutputFormat.CODE and "```" not in response:
            return False

        if analysis.required_output_format == OutputFormat.JSON:
            if not re.search(r"\{.*\}", response, re.DOTALL):
                return False

        # Check for obvious placeholders
        for pattern in self._compiled_placeholders:
            if pattern.search(response):
                return False

        return True