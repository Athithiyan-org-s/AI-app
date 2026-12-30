"""
Advanced Web Search and Grounding for ThinkFrame AI.

Implements search query generation, multi-source retrieval, source ranking,
evidence extraction, and citation generation.
"""

from __future__ import annotations
import re
import time
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
from .config import Config


class SourceType(Enum):
    OFFICIAL_DOCS = "official_docs"
    TECHNICAL_STANDARDS = "technical_standards"
    RFC = "rfc"
    GOVERNMENT = "government"
    ACADEMIC = "academic"
    ORIGINAL_REPO = "original_repo"
    MANUFACTURER = "manufacturer"
    EDUCATIONAL = "educational"
    NEWS = "news"
    GENERAL = "general"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source_type: SourceType
    domain: str
    date: Optional[str] = None
    relevance_score: float = 0.0
    authority_score: float = 0.0
    freshness_score: float = 0.0
    content: Optional[str] = None  # Full content if fetched


@dataclass
class SearchQuery:
    original_query: str
    reformulated_queries: List[str] = field(default_factory=list)
    search_terms: List[str] = field(default_factory=list)
    time_window: Optional[str] = None  # "d", "w", "m", "y"
    preferred_sources: List[SourceType] = field(default_factory=list)


@dataclass
class GroundedAnswer:
    answer: str
    citations: List[Dict[str, Any]]
    sources_used: List[SearchResult]
    confidence: float
    gaps: List[str] = field(default_factory=list)


class SearchEngine:
    """
    Advanced web search with multi-source retrieval and grounding.
    """

    # Trusted domains by source type
    TRUSTED_DOMAINS = {
        SourceType.OFFICIAL_DOCS: {
            "docs.python.org", "developer.mozilla.org", "docs.microsoft.com",
            "docs.aws.amazon.com", "cloud.google.com/docs", "kubernetes.io/docs",
            "docs.docker.com", "terraform.io/docs", "docs.ansible.com",
            "react.dev", "vuejs.org", "angular.io", "nextjs.org/docs",
        },
        SourceType.TECHNICAL_STANDARDS: {
            "w3.org", "ietf.org", "iso.org", "ecma-international.org",
            "openid.net", "oauth.net", "fidoalliance.org",
        },
        SourceType.RFC: {
            "rfc-editor.org", "datatracker.ietf.org", "tools.ietf.org",
        },
        SourceType.GOVERNMENT: {
            "nist.gov", "cisa.gov", "nsf.gov", "energy.gov",
            "gov.uk", "europa.eu", "canada.ca",
        },
        SourceType.ACADEMIC: {
            "arxiv.org", "scholar.google.com", "pubmed.ncbi.nlm.nih.gov",
            "ieeexplore.ieee.org", "acm.org", "springer.com",
            "nature.com", "science.org", "mit.edu", "stanford.edu",
        },
        SourceType.ORIGINAL_REPO: {
            "github.com", "gitlab.com", "bitbucket.org",
        },
        SourceType.MANUFACTURER: {
            "nvidia.com", "amd.com", "intel.com", "apple.com",
            "microsoft.com", "google.com", "aws.amazon.com",
        },
        SourceType.EDUCATIONAL: {
            "coursera.org", "edx.org", "udacity.com", "khanacademy.org",
            "mit.edu", "stanford.edu", "berkeley.edu", "cmU.edu",
        },
    }

    def __init__(self, config: Config):
        self.config = config
        self._cache: Dict[str, Tuple[List[SearchResult], float]] = {}
        self._cache_ttl = config.search.cache_ttl_seconds

    def search(
        self,
        query: str,
        analysis=None,
        max_results: int = None,
    ) -> List[SearchResult]:
        """
        Perform comprehensive web search with query reformulation and source ranking.

        Args:
            query: Original search query
            analysis: Optional intent analysis for context
            max_results: Maximum results to return

        Returns:
            Ranked list of search results
        """
        max_results = max_results or self.config.search.max_results

        # Check cache
        cache_key = hashlib.md5(query.encode()).hexdigest()
        if cache_key in self._cache:
            results, timestamp = self._cache[cache_key]
            if time.time() - timestamp < self._cache_ttl:
                return results[:max_results]

        # Build search query object
        search_query = self._build_search_query(query, analysis)

        # Generate multiple reformulated queries
        all_results = []
        for reformulated in search_query.reformulated_queries:
            results = self._execute_search(reformulated, search_query.time_window)
            all_results.extend(results)

        # Deduplicate by URL
        unique_results = self._deduplicate_results(all_results)

        # Classify and score sources
        scored_results = self._score_results(unique_results, search_query)

        # Rank by combined score
        scored_results.sort(key=lambda r: r.relevance_score * 0.5 + r.authority_score * 0.3 + r.freshness_score * 0.2, reverse=True)

        # Cache results
        self._cache[cache_key] = (scored_results, time.time())

        return scored_results[:max_results]

    def _build_search_query(self, query: str, analysis=None) -> SearchQuery:
        """Build structured search query with reformulations."""
        sq = SearchQuery(original_query=query)

        # Extract search terms
        sq.search_terms = self._extract_search_terms(query)

        # Determine time window
        sq.time_window = self._determine_time_window(query)

        # Determine preferred sources based on query type
        sq.preferred_sources = self._determine_preferred_sources(query, analysis)

        # Generate reformulated queries
        sq.reformulated_queries = self._generate_reformulations(query, sq.search_terms, analysis)

        return sq

    def _extract_search_terms(self, query: str) -> List[str]:
        """Extract key search terms from query."""
        # Remove question words
        stopwords = {
            "what", "how", "why", "when", "where", "who", "which",
            "is", "are", "was", "were", "be", "been", "being",
            "do", "does", "did", "can", "could", "will", "would",
            "should", "may", "might", "must", "shall",
            "the", "a", "an", "and", "or", "but", "if", "then",
            "to", "for", "in", "on", "at", "by", "with", "from",
            "of", "as", "is", "it", "this", "that", "these", "those",
        }

        # Extract meaningful terms
        words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9\-]+\b', query.lower())
        terms = [w for w in words if w not in stopwords and len(w) > 2]

        # Extract quoted phrases
        phrases = re.findall(r'"([^"]+)"', query)
        terms.extend(phrases)

        # Extract technical terms (camelCase, snake_case, versions)
        tech_terms = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)*\b|\b[a-z]+(?:_[a-z]+)+\b|\bv?\d+\.\d+(?:\.\d+)?\b', query)
        terms.extend([t.lower() for t in tech_terms])

        return list(set(terms))

    def _determine_time_window(self, query: str) -> Optional[str]:
        """Determine time window for search."""
        query_lower = query.lower()

        if any(w in query_lower for w in ["today", "now", "breaking", "live", "current"]):
            return "d"
        elif any(w in query_lower for w in ["this week", "weekly", "last week"]):
            return "w"
        elif any(w in query_lower for w in ["this month", "monthly", "recent", "latest", "new"]):
            return "m"
        elif any(w in query_lower for w in ["this year", "yearly", "2024", "2025"]):
            return "y"

        return None

    def _determine_preferred_sources(self, query: str, analysis=None) -> List[SourceType]:
        """Determine preferred source types based on query."""
        query_lower = query.lower()
        preferred = []

        # Technical queries prefer official docs and standards
        if any(w in query_lower for w in ["api", "sdk", "library", "framework", "documentation", "docs", "reference", "specification", "standard", "rfc", "protocol"]):
            preferred.extend([SourceType.OFFICIAL_DOCS, SourceType.TECHNICAL_STANDARDS, SourceType.RFC])

        # Programming queries prefer original repos and docs
        if any(w in query_lower for w in ["github", "gitlab", "repository", "source code", "implementation", "library", "package", "npm", "pypi", "cargo", "maven"]):
            preferred.extend([SourceType.ORIGINAL_REPO, SourceType.OFFICIAL_DOCS])

        # Security/standards queries
        if any(w in query_lower for w in ["security", "vulnerability", "cve", "compliance", "regulation", "gdpr", "hipaa", "pci", "iso"]):
            preferred.extend([SourceType.GOVERNMENT, SourceType.TECHNICAL_STANDARDS, SourceType.OFFICIAL_DOCS])

        # Academic/research queries
        if any(w in query_lower for w in ["research", "paper", "study", "arxiv", "academic", "peer reviewed", "journal", "conference"]):
            preferred.extend([SourceType.ACADEMIC, SourceType.EDUCATIONAL])

        # Hardware/manufacturer queries
        if any(w in query_lower for w in ["driver", "firmware", "hardware", "gpu", "cpu", "specs", "datasheet", "manual"]):
            preferred.extend([SourceType.MANUFACTURER, SourceType.OFFICIAL_DOCS])

        # Default to general if no specific preference
        if not preferred:
            preferred = [SourceType.OFFICIAL_DOCS, SourceType.EDUCATIONAL, SourceType.GENERAL]

        return list(set(preferred))

    def _generate_reformulations(self, query: str, terms: List[str], analysis=None) -> List[str]:
        """Generate reformulated search queries."""
        reformulations = [query]

        # Add site-specific searches for preferred sources
        if analysis and hasattr(analysis, 'required_tools'):
            pass  # Could use analysis for more targeted reformulations

        # Add technical term expansions
        tech_expansions = {
            "k8s": "kubernetes",
            "tf": "terraform",
            "js": "javascript",
            "ts": "typescript",
            "py": "python",
            "ml": "machine learning",
            "ai": "artificial intelligence",
            "llm": "large language model",
            "rag": "retrieval augmented generation",
            "api": "application programming interface",
            "sdk": "software development kit",
        }

        expanded_terms = []
        for term in terms:
            if term in tech_expansions:
                expanded_terms.append(tech_expansions[term])

        if expanded_terms:
            reformulations.append(" ".join(expanded_terms + terms))

        # Add "how to" variant for procedural queries
        if any(w in query.lower() for w in ["how", "implement", "create", "build", "setup", "configure"]):
            reformulations.append(f"how to {query}")

        # Add "best practices" variant
        if any(w in query.lower() for w in ["best", "recommended", "optimal", "efficient"]):
            reformulations.append(f"{query} best practices")

        # Add version-specific if version mentioned
        version_match = re.search(r'\b(\d+\.\d+(?:\.\d+)?)\b', query)
        if version_match:
            version = version_match.group(1)
            reformulations.append(f"{query} {version} documentation")

        return list(set(reformulations))[:5]  # Limit to 5 reformulations

    def _execute_search(self, query: str, time_window: str = None) -> List[SearchResult]:
        """
        Execute search query.
        This is a placeholder - in production would use actual search API.
        """
        # In a real implementation, this would call:
        # - DDGS (DuckDuckGo)
        # - Google Custom Search API
        # - Bing Search API
        # - SerpAPI
        # - Or a local search index

        # For now, return mock structure showing the expected format
        # The actual integration would be in the application layer
        return []

    def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Deduplicate results by URL."""
        seen_urls = set()
        unique = []

        for result in results:
            normalized_url = self._normalize_url(result.url)
            if normalized_url not in seen_urls:
                seen_urls.add(normalized_url)
                unique.append(result)

        return unique

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for deduplication."""
        parsed = urlparse(url)
        # Remove fragment, normalize path
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        return normalized.lower()

    def _score_results(self, results: List[SearchResult], search_query: SearchQuery) -> List[SearchResult]:
        """Score results by relevance, authority, and freshness."""
        for result in results:
            # Relevance score based on term overlap
            result.relevance_score = self._calculate_relevance(result, search_query.search_terms)

            # Authority score based on source type
            result.authority_score = self._calculate_authority(result)

            # Freshness score based on date
            result.freshness_score = self._calculate_freshness(result, search_query.time_window)

        return results

    def _calculate_relevance(self, result: SearchResult, search_terms: List[str]) -> float:
        """Calculate relevance based on term overlap."""
        if not search_terms:
            return 0.5

        text = f"{result.title} {result.snippet}".lower()
        matches = sum(1 for term in search_terms if term.lower() in text)
        return min(matches / len(search_terms), 1.0)

    def _calculate_authority(self, result: SearchResult) -> float:
        """Calculate authority score based on domain."""
        domain = result.domain.lower()

        # Check trusted domains
        for source_type, domains in self.TRUSTED_DOMAINS.items():
            for trusted in domains:
                if trusted in domain or domain.endswith("." + trusted):
                    # Higher score for more specific source types
                    scores = {
                        SourceType.RFC: 1.0,
                        SourceType.OFFICIAL_DOCS: 0.95,
                        SourceType.TECHNICAL_STANDARDS: 0.9,
                        SourceType.GOVERNMENT: 0.9,
                        SourceType.ORIGINAL_REPO: 0.85,
                        SourceType.MANUFACTURER: 0.85,
                        SourceType.ACADEMIC: 0.8,
                        SourceType.EDUCATIONAL: 0.75,
                        SourceType.NEWS: 0.6,
                        SourceType.GENERAL: 0.4,
                    }
                    return scores.get(source_type, 0.5)

        # Default authority based on TLD
        if domain.endswith(".gov") or domain.endswith(".edu"):
            return 0.8
        elif domain.endswith(".org"):
            return 0.6
        elif domain.endswith(".com"):
            return 0.5

        return 0.3

    def _calculate_freshness(self, result: SearchResult, time_window: str = None) -> float:
        """Calculate freshness score based on publication date."""
        if not result.date:
            return 0.5

        try:
            # Parse various date formats
            date_str = result.date.strip()
            pub_date = None

            for fmt in [
                "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ",
                "%d %b %Y", "%b %d, %Y", "%B %d, %Y",
                "%a, %d %b %Y %H:%M:%S %Z",  # RFC 2822
            ]:
                try:
                    pub_date = datetime.strptime(date_str, fmt).replace(tzinfo=timezone.utc)
                    break
                except ValueError:
                    continue

            if not pub_date:
                return 0.5

            now = datetime.now(timezone.utc)
            age_days = (now - pub_date).days

            # Score based on time window
            if time_window == "d":
                return max(0.0, 1.0 - age_days / 7)
            elif time_window == "w":
                return max(0.0, 1.0 - age_days / 30)
            elif time_window == "m":
                return max(0.0, 1.0 - age_days / 180)
            elif time_window == "y":
                return max(0.0, 1.0 - age_days / 730)

            # Default: prefer recent but not too aggressively
            return max(0.0, 1.0 - age_days / 365)

        except Exception:
            return 0.5

    def fetch_content(self, url: str, max_length: int = 10000) -> Optional[str]:
        """
        Fetch full content from a URL.
        Placeholder - would use requests/httpx in production.
        """
        # In production:
        # import requests
        # response = requests.get(url, timeout=10)
        # return response.text[:max_length]
        return None

    def extract_evidence(self, results: List[SearchResult], query: str) -> List[Dict[str, Any]]:
        """Extract relevant evidence snippets from search results."""
        evidence = []

        for i, result in enumerate(results):
            # Combine snippet with fetched content if available
            text = result.content or result.snippet

            # Find relevant sentences
            sentences = re.split(r'[.!?]+', text)
            relevant = []

            query_terms = set(query.lower().split())
            for sent in sentences:
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                sent_terms = set(sent.lower().split())
                overlap = len(query_terms & sent_terms)
                if overlap > 0:
                    relevant.append((sent, overlap))

            # Sort by relevance
            relevant.sort(key=lambda x: x[1], reverse=True)

            # Take top 3 sentences
            for sent, score in relevant[:3]:
                evidence.append({
                    "source_id": i + 1,
                    "title": result.title,
                    "url": result.url,
                    "text": sent,
                    "relevance": score,
                    "source_type": result.source_type.value,
                })

        return evidence

    def ground_answer(
        self,
        answer: str,
        evidence: List[Dict[str, Any]],
        min_support: float = 0.5,
    ) -> GroundedAnswer:
        """
        Ground an answer in evidence, adding citations.
        """
        # This would use an LLM to verify claims against evidence
        # For now, return structure
        citations = []
        sources_used = []

        for ev in evidence:
            if ev["relevance"] >= min_support:
                citations.append({
                    "claim": ev["text"][:200],
                    "source": ev["source_id"],
                    "url": ev["url"],
                })
                sources_used.append(ev["source_id"])

        return GroundedAnswer(
            answer=answer,
            citations=citations,
            sources_used=sources_used,
            confidence=0.8 if citations else 0.4,
        )


class WebSearchProvider:
    """
    Abstract base for web search providers.
    """

    async def search(self, query: str, max_results: int = 10) -> List[SearchResult]:
        raise NotImplementedError


class DDGSProvider(WebSearchProvider):
    """DuckDuckGo search provider using ddgs library."""

    def __init__(self):
        try:
            from ddgs import DDGS
            self.ddgs = DDGS()
        except ImportError:
            self.ddgs = None

    async def search(self, query: str, max_results: int = 10) -> List[SearchResult]:
        if not self.ddgs:
            return []

        try:
            results = self.ddgs.text(query, max_results=max_results)
            search_results = []

            for r in results:
                url = r.get("href", "")
                domain = urlparse(url).netloc if url else ""

                search_results.append(SearchResult(
                    title=r.get("title", ""),
                    url=url,
                    snippet=r.get("body", ""),
                    source_type=self._classify_source(domain),
                    domain=domain,
                ))

            return search_results
        except Exception:
            return []

    def _classify_source(self, domain: str) -> SourceType:
        domain = domain.lower()
        for source_type, domains in SearchEngine.TRUSTED_DOMAINS.items():
            for d in domains:
                if d in domain:
                    return source_type
        return SourceType.GENERAL