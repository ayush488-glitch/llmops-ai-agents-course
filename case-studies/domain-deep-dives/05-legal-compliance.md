# Legal / Compliance: Agents That Lawyers Trust (Or Don't)

## Domain Constraints

Legal is uniquely adversarial. When an agent says "this contract is safe", a lawyer might bet their career on it. When an agent is wrong, the cost is measured in lawsuits, regulatory fines, and destroyed client relationships.

**The immutable constraints:**

- **Precision > Recall.** In legal, a false positive (saying something is a problem when it's not) is manageable. A false negative (missing a real problem) is catastrophic. Lawyers would rather review 10 false alarms than miss 1 real issue.
- **Jurisdiction-specific rules are not optional.** Contract law in California is different from New York. Immigration law in 2024 is different from 2025. Agents must know the specific rule set.
- **Explainability is non-negotiable.** Lawyers must be able to trace every legal claim back to a source. "The model said so" is professional malpractice. Citations are required.
- **Confidentiality is sacred.** Attorney-client privilege is sacred in law. A model trained on past cases exposes clients. Data must be fully anonymized or work only on client data, not shared data.

---

## Architecture Focus

The pattern across legal tech companies isn't "smarter LLMs". It's **provenance-aware design with domain expert validation**.

```
┌─────────────────────────────────────────────┐
│ Legal Document (contract, brief, motion)   │
└────────────────┬────────────────────────────┘
                 │
      ┌──────────▼──────────┐
      │ Document Parsing    │
      │ (identify sections) │
      └──────────┬──────────┘
                 │
      ┌──────────▼──────────────────────────┐
      │ Legal Agent (narrow scope)          │
      │ "Find clauses that violate X law"   │
      │ (scope limited to single document)  │
      └──────────┬──────────────────────────┘
                 │
      ┌──────────▼──────────────────────────┐
      │ Evidence Retrieval                   │
      │ - Case law (JustiaAPI, Google Docs)  │
      │ - Statutes (state.gov, congress.gov) │
      │ - Regulations (eCFR, administrative) │
      │ - Legal restatements                 │
      └──────────┬──────────────────────────┘
                 │
      ┌──────────▼──────────────────────────┐
      │ Fact Checking                        │
      │ - Does the citation actually say...? │
      │ - Is the cite current? (not overruled?) │
      │ - Is the cite on point?              │
      └──────────┬──────────────────────────┘
                 │
      ┌──────────▼──────────────────────────┐
      │ Lawyer Review + Override             │
      │ - Lawyer can reject reasoning        │
      │ - Lawyer can dispute citations       │
      │ - Lawyer documents their decision    │
      └──────────┬──────────────────────────┘
                 │
      ┌──────────▼──────────────────────────┐
      │ Opinion Generation                   │
      │ (with full source attribution)       │
      └──────────────────────────────────────┘
```

**Key principle:** Agent finds problems. Lawyer says which problems matter. Agent never says "this is legal" without a lawyer reviewing.

---

## Case Studies: Architecture + Design Decisions

### 1. Harvey — Agent Architecture for Legal AI + Domain Expert Evaluation

**The Problem:** Building an agent that lawyers trust. Most lawyers won't trust AI with legal advice. How do you design an agent that earns trust, not just confidence?

**Architecture Decision:**

```python
# Harvey's "cite-every-claim" pattern
# Every legal claim must have a source

from dataclasses import dataclass
from typing import Optional

@dataclass
class LegalClaim:
    claim: str  # "This clause violates California contract law"
    jurisdiction: str  # "California"
    applicable_law: str  # "California Civil Code § 1670.5"
    primary_source: dict  # URL, retrieved_at, text
    supporting_sources: list[dict]  # Additional citations
    confidence: float  # 0.0-1.0
    reasoning: str  # "Because..."

class HarveyLegalAgent:
    """Agent that cites every claim"""
    
    async def analyze_contract(self, contract_text: str, jurisdiction: str) -> list[LegalClaim]:
        """Analyze contract for legal issues"""
        
        claims = []
        
        # Step 1: Identify sections (parsing, deterministic)
        sections = await self._parse_sections(contract_text)
        
        # Step 2: For each section, identify potential issues
        for section in sections:
            potential_issues = await self._identify_issues(
                section,
                jurisdiction
            )
            
            # Step 3: CRITICAL - Find sources for each issue
            for issue in potential_issues:
                sourced_claim = await self._source_claim(
                    issue,
                    jurisdiction
                )
                
                claims.append(sourced_claim)
        
        return claims
    
    async def _identify_issues(self, section: dict, jurisdiction: str) -> list[str]:
        """What might be wrong with this section?"""
        
        # Use agent to identify problems
        # Example: "This indemnification clause might be too broad"
        
        issues = []
        
        if "indemnif" in section["text"].lower():
            issues.append("Indemnification clause")
        
        if "limitation of liability" in section["text"].lower():
            issues.append("Limitation of liability")
        
        if "force majeure" in section["text"].lower():
            issues.append("Force majeure clause")
        
        return issues
    
    async def _source_claim(self, issue: str, jurisdiction: str) -> LegalClaim:
        """Find legal sources for the issue"""
        
        # Step 1: Find applicable law
        # Example: "Indemnification clauses in California are governed by..."
        
        # Search statutes
        applicable_statute = await self._find_applicable_statute(
            issue,
            jurisdiction
        )
        
        # Search case law
        supporting_cases = await self._find_relevant_cases(
            issue,
            jurisdiction
        )
        
        # Step 2: CRITICAL - Verify the source actually supports the claim
        verification = await self._verify_source(
            issue,
            applicable_statute,
            supporting_cases
        )
        
        # Construct claim
        claim = LegalClaim(
            claim=f"{issue} in {jurisdiction} may violate {applicable_statute.code}",
            jurisdiction=jurisdiction,
            applicable_law=applicable_statute.code,
            primary_source={
                "url": applicable_statute.url,
                "retrieved_at": now(),
                "text": applicable_statute.text,
            },
            supporting_sources=[
                {
                    "citation": case.citation,
                    "holding": case.holding,
                    "year": case.year,
                    "url": case.url,
                }
                for case in supporting_cases
            ],
            confidence=verification.confidence,
            reasoning=f"Under {applicable_statute.code}, {applicable_statute.summary}",
        )
        
        return claim
    
    async def _verify_source(
        self,
        issue: str,
        statute: dict,
        cases: list[dict]
    ) -> dict:
        """CRITICAL - Does the source actually support the claim?"""
        
        # This is where hallucination detection happens
        
        # Check 1: Does the statute text actually discuss this issue?
        statute_text = statute["text"]
        if issue.lower() not in statute_text.lower():
            return {
                "verified": False,
                "reason": "Statute text doesn't mention the issue",
                "confidence": 0.0,
            }
        
        # Check 2: Are the cases actually on point?
        relevant_cases = []
        for case in cases:
            # Does the case discuss the same issue?
            case_text = case["summary"]
            if issue.lower() in case_text.lower():
                relevant_cases.append(case)
        
        if not relevant_cases:
            return {
                "verified": False,
                "reason": "No cases found that discuss this issue",
                "confidence": 0.0,
            }
        
        # Check 3: Are the cases current? (Not overruled?)
        current_cases = []
        for case in relevant_cases:
            is_current = await self._check_if_overruled(case)
            if not is_current:
                continue
            current_cases.append(case)
        
        if not current_cases:
            return {
                "verified": False,
                "reason": "All relevant cases have been overruled",
                "confidence": 0.0,
            }
        
        # Check 4: What's the consensus?
        # (Single case is weaker than multiple cases agreeing)
        
        consensus_strength = len(current_cases)
        
        if consensus_strength >= 3:
            confidence = 0.9
        elif consensus_strength >= 1:
            confidence = 0.7
        else:
            confidence = 0.5
        
        return {
            "verified": True,
            "confidence": confidence,
            "reason": f"Supported by {consensus_strength} relevant cases",
        }

# Lawyer workflow
class LawyerReviewUI:
    """Lawyer reviews agent's findings"""
    
    async def review_claims(self, claims: list[LegalClaim]) -> dict:
        """Lawyer accepts or disputes claims"""
        
        # UI shows claims in order of confidence
        ranked = sorted(claims, key=lambda c: -c.confidence)
        
        for claim in ranked:
            if claim.confidence < 0.7:
                # Lawyer may want to skip low-confidence claims
                user_decision = await self.ask_lawyer(
                    "This claim is low confidence. Skip?"
                )
                if user_decision == "skip":
                    continue
            
            # Show claim with sources
            print(f"\n{claim.claim}")
            print(f"Applicable Law: {claim.applicable_law}")
            print(f"Statute URL: {claim.primary_source['url']}")
            print(f"Confidence: {claim.confidence:.0%}")
            print(f"\nSupporting Cases:")
            for case in claim.supporting_sources:
                print(f"  - {case['citation']} ({case['year']}): {case['holding']}")
            
            # Lawyer decision
            decision = await self.ask_lawyer(
                "Agree with this finding? [yes/no/dispute]"
            )
            
            if decision == "dispute":
                # Lawyer provides their reasoning
                lawyer_reasoning = await self.ask_lawyer(
                    "Why do you dispute this?"
                )
                
                # Log for model training
                await self.log_lawyer_dispute({
                    "claim": claim,
                    "lawyer_dispute_reason": lawyer_reasoning,
                })

# Model improvement
class ContinuousImprovement:
    """Learn from lawyer feedback"""
    
    async def train_on_lawyer_disputes(self):
        """Improve based on what lawyers disagreed with"""
        
        # Collect disputes
        disputes = await self.db.get_lawyer_disputes()
        
        # Pattern: "Agent said X but lawyer disagreed because..."
        
        for dispute in disputes:
            # What was the agent wrong about?
            claim = dispute["claim"]
            lawyer_reason = dispute["lawyer_dispute_reason"]
            
            # Example:
            # Claim: "Indemnity clause violates CA law"
            # Lawyer: "Actually, it's enforceable because of CA Civil Code § 2782"
            
            # Training signal: This specific claim + law combination
            # results in a false positive
            
            # Tag these patterns and improve
```

**Why This Works:**

- Every claim is cited. If the source doesn't support the claim, the lawyer catches it.
- Confidence scores are based on evidence (number of supporting cases), not just model certainty.
- Lawyer feedback is systematically collected for improvement.

**What to Learn:** In legal, citability is the feature. Agents without citations are not useful; they're dangerous.

---

### 2. Thomson Reuters — Multi-Domain Legal/Tax/Compliance Orchestration

**The Problem:** Legal issues cross domains. A contract might have tax implications. A tax filing might have compliance implications. Agents need to understand multi-domain interactions.

**Architecture Decision:**

```python
# Thomson Reuters' "domain-specific agents + orchestrator" pattern

class LegalDomain:
    """Agent specialized in contracts"""
    pass

class TaxDomain:
    """Agent specialized in tax code"""
    pass

class ComplianceDomain:
    """Agent specialized in regulatory requirements"""
    pass

class MultiDomainOrchestrator:
    """Route to right domain(s)"""
    
    def __init__(self):
        self.legal_agent = LegalDomain()
        self.tax_agent = TaxDomain()
        self.compliance_agent = ComplianceDomain()
    
    async def analyze_contract(self, contract: str) -> dict:
        """Analyze contract across domains"""
        
        # Step 1: Legal analysis
        legal_findings = await self.legal_agent.analyze(contract)
        
        # Step 2: Check if legal findings have tax implications
        tax_implications = []
        for finding in legal_findings:
            if self._has_tax_implications(finding):
                # Escalate to tax agent
                tax_finding = await self.tax_agent.analyze(
                    contract,
                    legal_context=finding
                )
                tax_implications.append(tax_finding)
        
        # Step 3: Check if there are compliance implications
        compliance_implications = []
        for finding in legal_findings + tax_implications:
            if self._has_compliance_implications(finding):
                compliance_finding = await self.compliance_agent.analyze(
                    contract,
                    prior_findings=[finding]
                )
                compliance_implications.append(compliance_finding)
        
        # Step 4: Synthesize
        return {
            "legal": legal_findings,
            "tax": tax_implications,
            "compliance": compliance_implications,
            "synthesis": await self._synthesize(
                legal_findings,
                tax_implications,
                compliance_implications,
            ),
        }
    
    def _has_tax_implications(self, legal_finding: dict) -> bool:
        """Does this legal issue affect taxes?"""
        
        tax_keywords = [
            "payment", "revenue", "deduction", "cost", "basis",
            "capital gains", "ordinary income", "partnership",
        ]
        
        if any(kw in legal_finding["claim"].lower() for kw in tax_keywords):
            return True
        
        return False
    
    def _has_compliance_implications(self, finding: dict) -> bool:
        """Does this issue affect compliance?"""
        
        compliance_keywords = [
            "export", "sanctions", "GDPR", "CCPA", "HIPAA",
            "AML", "KYC", "regulatory", "approval",
        ]
        
        if any(kw in finding["claim"].lower() for kw in compliance_keywords):
            return True
        
        return False
    
    async def _synthesize(
        self,
        legal: list,
        tax: list,
        compliance: list
    ) -> str:
        """Synthesize findings across domains"""
        
        # Example synthesis:
        # "This payment term is legally enforceable but has tax
        #  implications (capital gains treatment). Also check
        #  HIPAA compliance if client data is involved."
        
        synthesis = "Based on analysis across legal, tax, and compliance:\n\n"
        
        if legal:
            synthesis += f"LEGAL: {len(legal)} findings\n"
            for finding in legal:
                synthesis += f"  - {finding['claim']}\n"
        
        if tax:
            synthesis += f"\nTAX: {len(tax)} implications\n"
            for finding in tax:
                synthesis += f"  - {finding['claim']}\n"
        
        if compliance:
            synthesis += f"\nCOMPLIANCE: {len(compliance)} implications\n"
            for finding in compliance:
                synthesis += f"  - {finding['claim']}\n"
        
        synthesis += "\nACTION: Lawyer review recommended"
        
        return synthesis
```

**Why This Works:**

- Each domain has a specialized agent (not one monolithic LLM).
- Orchestrator routes based on content, not user preference.
- Cross-domain implications are caught by escalation.

**What to Learn:** In complex domains (legal, tax, compliance), specialize by domain. Let domain experts build domain agents. Orchestrate at a higher level.

---

### 3. Navismart AI — Immigration Document Automation

**The Problem:** Immigration law is jurisdiction-specific and changes constantly. An agent must know: which country's rules? What's the current filing deadline? What documents are required?

**Architecture Decision:**

```python
# Navismart's "jurisdiction-aware + real-time update" pattern

from dataclasses import dataclass
from datetime import datetime

@dataclass
class ImmigrationContext:
    from_country: str
    to_country: str
    visa_type: str  # "H-1B", "Green Card", etc.
    current_date: datetime
    applicant_info: dict  # Age, education, work history, etc.

class ImmigrationAgent:
    """Agent specialized in immigration law"""
    
    def __init__(self):
        # Load jurisdiction-specific rules
        self.rules_by_jurisdiction = {}
        self._load_all_jurisdictions()
        
        # Set up real-time updates
        self._subscribe_to_policy_changes()
    
    def _load_all_jurisdictions(self):
        """Load rules for all immigration jurisdictions"""
        
        # Example: US H-1B
        self.rules_by_jurisdiction["US_H1B"] = {
            "filing_deadline": {
                "2024": datetime(2024, 4, 1),
                "2025": datetime(2025, 3, 17),  # Announced in advance
            },
            "required_documents": [
                "Form I-129",
                "Labor Condition Application (LCA)",
                "Job description",
                "Proof of degree",
                "Passport",
            ],
            "processing_time": 180,  # days
            "approval_rate": 0.70,  # 70% historically
        }
        
        # Example: Canada Express Entry
        self.rules_by_jurisdiction["CA_EE"] = {
            "crs_score_required": 460,  # Current cutoff
            "processing_time": 180,
            "required_documents": [
                "ECA (Educational Credential Assessment)",
                "Language test scores (IELTS or TEF)",
                "Passport",
                "Medical exam",
                "Police clearance",
            ],
        }
    
    def _subscribe_to_policy_changes(self):
        """Monitor policy changes in real-time"""
        
        # Subscribe to USCIS alerts
        # Subscribe to Canada Immigration alerts
        # Subscribe to UK Home Office updates
        
        # When policy changes, update rules
        async def on_policy_change(country, change):
            self.rules_by_jurisdiction[country].update(change)
            
            # Log for audit
            await self.log_policy_change(country, change)
    
    async def generate_checklist(
        self,
        context: ImmigrationContext
    ) -> dict:
        """Generate document checklist for applicant"""
        
        # Step 1: Identify applicable rules
        jurisdiction_key = f"{context.to_country}_{context.visa_type}"
        rules = self.rules_by_jurisdiction.get(jurisdiction_key)
        
        if not rules:
            return {
                "error": f"No rules found for {context.to_country} {context.visa_type}",
                "action": "Manual review required",
            }
        
        # Step 2: Check if deadline has passed
        current_filing_deadline = rules.get("filing_deadline", {}).get(
            str(context.current_date.year)
        )
        
        if context.current_date > current_filing_deadline:
            return {
                "error": "Filing deadline has passed",
                "next_deadline": rules.get("filing_deadline", {}).get(
                    str(context.current_date.year + 1)
                ),
                "action": "Deadline is closed; wait for next year",
            }
        
        # Step 3: Check applicant eligibility
        eligibility = await self._check_eligibility(context, rules)
        
        if not eligibility["eligible"]:
            return {
                "error": eligibility["reason"],
                "action": eligibility["recommendation"],
            }
        
        # Step 4: Generate checklist
        checklist = {
            "visa_type": context.visa_type,
            "filing_deadline": current_filing_deadline,
            "processing_time": f"{rules['processing_time']} days",
            "documents": [
                {
                    "document": doc,
                    "required": True,
                    "processing_notes": await self._get_processing_notes(
                        doc,
                        context
                    ),
                }
                for doc in rules["required_documents"]
            ],
            "success_rate": rules.get("approval_rate", "Unknown"),
            "notes": [
                "Submit all documents at once",
                "Ensure documents are certified/notarized if required",
                f"Processing time: approximately {rules['processing_time']} days",
            ],
        }
        
        return checklist
    
    async def _check_eligibility(
        self,
        context: ImmigrationContext,
        rules: dict
    ) -> dict:
        """Is applicant eligible?"""
        
        # Rule-based checks (jurisdiction-specific)
        
        # H-1B specific: Must have bachelor's degree
        if context.visa_type == "H-1B":
            if context.applicant_info.get("degree_level") != "bachelor":
                return {
                    "eligible": False,
                    "reason": "H-1B requires bachelor's degree or equivalent",
                    "recommendation": "Consider other visa categories",
                }
        
        # Express Entry specific: CRS score
        if context.visa_type == "EE":
            crs_required = rules.get("crs_score_required")
            crs_actual = await self._calculate_crs_score(context.applicant_info)
            
            if crs_actual < crs_required:
                return {
                    "eligible": False,
                    "reason": f"CRS score {crs_actual} < required {crs_required}",
                    "recommendation": f"Improve score by {crs_required - crs_actual} points",
                }
        
        return {"eligible": True}

# Key insight
# - Rules are VERSIONED by year/jurisdiction
# - Updates are pushed in real-time
# - Eligibility checks are deterministic (not ML-based)
# - Lawyer still reviews before applicant submits
```

**Why This Works:**

- Jurisdiction rules are explicitly versioned and updated.
- Checklists are generated from rules, not hallucinated.
- Eligibility checks are rule-based, not heuristic-based.

**What to Learn:** In legal domains with frequent policy changes, build systems that are updatable without retraining. Treat rules as data, not knowledge baked into the model.

---

### 4. Activeloop — Memory Agents for Patent Processing

**The Problem:** Patent prosecution involves 1000+ pages of documents: specifications, claims, office actions, prior art, response briefs. Agents need to keep track of what's been discussed, what's been rejected, what the current status is.

**Architecture Decision:**

```python
# Activeloop's "persistent memory for legal documents" pattern

class PatentProcessingMemory:
    """Memory system for patent prosecution"""
    
    def __init__(self, patent_id: str):
        self.patent_id = patent_id
        self.memory_store = DeepLake(
            name=f"patent_memory_{patent_id}",
            read_only=False,
        )
    
    async def ingest_office_action(self, office_action_text: str):
        """When USPTO issues an office action, ingest it into memory"""
        
        # Parse office action
        rejections = await self._parse_rejections(office_action_text)
        
        # Store in memory
        memory_entry = {
            "document_type": "office_action",
            "date": now(),
            "rejections": rejections,
            "deadline": self._calculate_deadline(office_action_text),
        }
        
        await self.memory_store.add(memory_entry)
    
    async def remember_prior_art(self, reference: str):
        """Store references we've cited"""
        
        memory_entry = {
            "document_type": "prior_art",
            "reference": reference,
            "cited_by_examiner": False,  # True if examiner brought it up
        }
        
        await self.memory_store.add(memory_entry)
    
    async def current_status(self) -> str:
        """What's the current state?"""
        
        # Query memory: What rejections are outstanding?
        outstanding = await self.memory_store.search(
            query="outstanding rejections",
            limit=10,
        )
        
        if not outstanding:
            return "All rejections have been addressed"
        
        status = "Outstanding Rejections:\n"
        for rejection in outstanding:
            status += f"  - {rejection['rejection']}\n"
        
        return status
    
    async def draft_response(self) -> str:
        """Draft a response to office action"""
        
        # Retrieve context from memory
        context = await self.memory_store.search(
            query="previous arguments for this claim",
            limit=5,
        )
        
        # Generate response
        response = await self._generate_response(context)
        
        # Store in memory for future reference
        await self.memory_store.add({
            "document_type": "response",
            "arguments": response,
            "date": now(),
        })
        
        return response

# Why this matters
# Patent prosecution can last 5-10 years, with 50+ office actions
# Without memory, agent would repeat arguments, contradict itself
# With memory, agent maintains consistency across years

# Example interaction
# Year 1: "Claim is novel because it uses technique X"
# Year 3: Examiner: "Prior art Y anticipates claim"
# Without memory: "But we said X was novel!" (confusion)
# With memory: "We previously argued X. Prior art Y doesn't show X. Here's proof."
```

**Why This Works:**

- Memory persists across years of prosecution.
- Agent can reference what was said before, what was rejected, what was accepted.
- This enables coherent, consistent prosecution strategy.

**What to Learn:** Legal work is inherently stateful. Agents need memory systems that can be searched, updated, and referenced. Don't treat legal documents as one-off analysis; treat them as a corpus that builds over time.

---

## Key Design Question

**When an agent says "this clause violates local law" — what architecture gives you confidence that statement is trustworthy?**

My answer:

```python
class TrustworthyLegalAgent:
    """Agent that earns lawyer trust"""
    
    async def analyze_clause(
        self,
        clause_text: str,
        jurisdiction: str,
    ) -> dict:
        """Analyze clause with full provenance"""
        
        # Phase 1: IDENTIFY the issue
        potential_issues = await self._identify_issues(
            clause_text,
            jurisdiction
        )
        
        # Phase 2: RESEARCH the law
        legal_findings = []
        for issue in potential_issues:
            # Find primary sources
            statute = await self._find_statute(issue, jurisdiction)
            cases = await self._find_cases(issue, jurisdiction)
            
            legal_findings.append({
                "issue": issue,
                "statute": statute,
                "cases": cases,
            })
        
        # Phase 3: VERIFY each source
        verified = []
        for finding in legal_findings:
            # Does the statute actually prohibit this?
            statute_applies = await self._verify_statute(
                finding["statute"],
                finding["issue"],
                clause_text
            )
            
            if not statute_applies:
                continue
            
            # Are the cases current?
            current_cases = await self._filter_current_cases(
                finding["cases"]
            )
            
            if not current_cases:
                continue
            
            verified.append({
                "issue": finding["issue"],
                "statute": finding["statute"],
                "cases": current_cases,
                "confidence": self._calculate_confidence(
                    statute_ok=statute_applies,
                    cases=current_cases
                ),
            })
        
        # Phase 4: PRESENT with full attribution
        analysis = {
            "clause_text": clause_text,
            "jurisdiction": jurisdiction,
            "findings": verified,
            "summary": await self._synthesize(verified),
            "disclaimer": "This is legal research, not legal advice. Consult a lawyer.",
            "timestamp": now(),
            "model_version": "2.1.0",
        }
        
        # Phase 5: ALLOW LAWYER TO VERIFY
        # Lawyer sees: clause, analysis, every source cited
        # Lawyer can: accept, dispute, edit
        
        return analysis
    
    async def _verify_statute(
        self,
        statute: dict,
        issue: str,
        clause_text: str
    ) -> bool:
        """Does the statute actually apply here?"""
        
        # CRITICAL: Read the statute text
        statute_text = statute["text"]
        
        # Check 1: Does statute mention the issue?
        if issue.lower() not in statute_text.lower():
            return False
        
        # Check 2: Is the statute currently in force?
        if statute.get("repealed"):
            return False
        
        # Check 3: Does the clause text trigger the statute?
        # Example: statute says "no unilateral termination"
        # Clause says "Party A may terminate at will"
        # These clearly conflict
        
        conflict = await self._detect_conflict(
            statute_text,
            clause_text
        )
        
        return conflict
    
    async def _calculate_confidence(
        self,
        statute_ok: bool,
        cases: list
    ) -> float:
        """How confident should we be?"""
        
        if not statute_ok:
            return 0.0
        
        # Confidence based on case law consensus
        if len(cases) >= 3:
            return 0.95  # Multiple courts agree
        elif len(cases) == 1:
            return 0.70  # Single case
        else:
            return 0.50  # Statute only, no cases
    
    async def _synthesize(self, verified: list) -> str:
        """Human-readable summary"""
        
        if not verified:
            return "No legal violations found based on current research."
        
        summary = f"Found {len(verified)} potential issues:\n\n"
        
        for finding in verified:
            summary += f"ISSUE: {finding['issue']}\n"
            summary += f"STATUTE: {finding['statute']['citation']}\n"
            summary += f"CASE LAW: {len(finding['cases'])} relevant cases\n"
            summary += f"CONFIDENCE: {finding['confidence']:.0%}\n"
            summary += f"RECOMMENDATION: Consult a lawyer in {finding['statute']['jurisdiction']}\n\n"
        
        return summary

# The answer: Trust comes from:
# 1. Every claim has a source (statute or case)
# 2. Every source is verified (text actually says X)
# 3. Every source is current (not overruled, not repealed)
# 4. Confidence is based on evidence, not model certainty
# 5. Lawyer can see full chain of reasoning
# 6. Lawyer can dispute any step
# 7. System learns from disputes
```

---

## Cross-Domain Lessons

1. **Citations are the foundation of trustworthiness.**
   - In legal, "because the model said so" is worthless.
   - Every claim must trace back to statute, case law, or regulation.
   - If the source doesn't actually support the claim, the system fails.

2. **Jurisdiction matters more than generality.**
   - Don't build one legal agent. Build jurisdiction-specific agents.
   - Law in California ≠ law in New York ≠ law in Germany.
   - Agents must know the specific rule set.

3. **Precision > Recall in high-stakes domains.**
   - A false positive (flag a non-issue) is forgivable.
   - A false negative (miss a real issue) is catastrophic.
   - Design accordingly.

4. **Legal work is stateful.**
   - Contracts, prosecutions, litigations all evolve over time.
   - Agents need memory systems to track changes.
   - Context from prior interactions is essential.

5. **Lawyer review is not a fallback; it's the primary interface.**
   - Agents provide analysis. Lawyers make decisions.
   - The agent's job is to reduce lawyer cognitive load, not replace lawyer judgment.
   - If you remove the lawyer from the loop, you've built a dangerous product.

6. **Policy changes are continuous.**
   - Immigration rules change yearly. Tax codes change monthly.
   - Systems must be updatable without retraining.
   - Build rules as data, not knowledge baked into the model.

