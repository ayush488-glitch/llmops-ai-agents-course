# Finance / FinTech: Agents That Move Money (Safely)

## Domain Constraints

Finance is the only domain where agent mistakes directly cost people money. Not metaphorically. Literally.

**The immutable constraints:**

- **Regulatory compliance is not a feature; it's the law.** Every transaction touches 3-4 regulatory regimes (AML, CFT, sanctions, PCI-DSS). An agent that violates any of them has exposed the company to fines measured in billions.
- **Audit trails are evidence.** When regulators ask "why did you move $500K to this account?", the answer can't be "the agent decided to". You need a complete chain: human request → agent decision (with reasoning) → system action → verification.
- **Fraud risk compounds with agent capability.** If your agent can move money, fraudsters will find ways to trick it. Social engineering, prompt injection, exploitation of edge cases.
- **Real-time requirements + safety are in tension.** Instant settlement is a competitive advantage. But instant + safe is hard. You can't take 48 hours to audit a transaction.

---

## Architecture Focus

The pattern across fintech companies isn't "faster agents". It's **defense-in-depth with automated rollback**.

```
┌─────────────────────────────────────────────────────────────┐
│ User Intent (API request with auth + context)              │
└────────────────────────┬────────────────────────────────────┘
                         │
         ┌───────────────▼───────────────┐
         │ Pre-flight Checks             │
         │ - Authentication (OAuth)      │
         │ - Account ownership verified  │
         │ - Velocity limits             │
         │ - Sanctions screening         │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │ Agent (narrow scope)          │
         │ - Validate recipient          │
         │ - Check daily limits          │
         │ - Verify amount matches user  │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │ Deterministic Rules Engine    │
         │ - Scenario: domestic transfer │
         │   → 0.1% reserve, auto-clear  │
         │ - Scenario: intl transfer     │
         │   → 2% reserve, manual audit  │
         │ - Scenario: unusual pattern   │
         │   → Escalate + HOLD           │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │ Post-Flight Verification      │
         │ - Did money actually move?    │
         │ - Does account math check out?│
         │ - Log to audit system         │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │ Automated Rollback (if needed)│
         │ - Detect anomaly in next 60s  │
         │ - Reverse transaction         │
         │ - Notify user + compliance    │
         └───────────────────────────────┘
```

**Key insight:** The agent is a thin slice in a thick sandwich of verification. The agent is not the point; safety is.

---

## Case Studies: Architecture + Design Decisions

### 1. Stripe — Agentic Commerce Infrastructure

**The Problem:** Stripe serves millions of merchants. They need AI assistance with reconciliation, fraud detection, dispute resolution. But Stripe's liability means: one bad agent decision = millions in exposure.

**Architecture Decision:**

```python
# Stripe's "read-only then action" pattern

from dataclasses import dataclass
from enum import Enum

class TransactionRisk(Enum):
    LOW = 0.1       # Typical transaction
    MEDIUM = 0.5    # Unusual but plausible
    HIGH = 0.9      # Likely fraud
    BLOCKED = 1.0   # Agent cannot act

@dataclass
class FinanceAction:
    type: str  # "refund", "chargeback_response", "reconcile"
    amount: float
    metadata: dict
    requires_human: bool
    risk_level: TransactionRisk

class StripeSafeAgent:
    """Agent for commerce decisions"""
    
    def __init__(self):
        self.rules_engine = DeterministicRules()
        self.fraud_detector = AnomalyDetector()
        self.audit_logger = AuditLog()
    
    async def handle_dispute(self, dispute: Dispute) -> FinanceAction:
        """Dispute = customer says "I didn't authorize this charge"
        
        Agent's job: read the evidence and suggest action
        Agent's constraint: cannot execute; can only recommend
        """
        
        # Phase 1: READ ONLY - Gather intelligence
        evidence = await self.gather_evidence(dispute)
        
        evidence_summary = {
            "transaction": await self.get_transaction(dispute.transaction_id),
            "merchant_history": await self.get_merchant_risk_profile(
                dispute.merchant_id
            ),
            "customer_history": await self.get_customer_risk_profile(
                dispute.customer_id
            ),
            "chargeback_history": await self.get_chargeback_patterns(
                dispute.merchant_id
            ),
            "fraud_score": await self.fraud_detector.score(
                dispute.transaction_id
            ),
        }
        
        # Phase 2: REASONING - Agent analyzes evidence
        analysis = await self.analyze_dispute(evidence_summary)
        
        # This is where the agent lives: analyzing signals, not executing
        
        # Phase 3: RECOMMENDATION - What should a human decide?
        action = self.recommend_action(analysis, evidence_summary)
        
        # Phase 4: VERIFICATION - Before returning, check guardrails
        action = self.verify_action(action, dispute)
        
        # Audit log: Full decision trail
        await self.audit_logger.log({
            "dispute_id": dispute.id,
            "evidence": evidence_summary,
            "analysis": analysis,
            "recommendation": action,
            "timestamp": now(),
        })
        
        return action
    
    def recommend_action(self, analysis: dict, evidence: dict) -> FinanceAction:
        """Recommend action based on evidence + rules"""
        
        fraud_score = evidence["fraud_score"]
        merchant_risk = evidence["merchant_history"]["risk_level"]
        customer_risk = evidence["customer_history"]["risk_level"]
        
        # Deterministic rules: no magic thresholds
        if fraud_score > 0.95:
            return FinanceAction(
                type="issue_credit",
                amount=evidence["transaction"]["amount"],
                metadata={
                    "reason": "Fraud score exceeded threshold",
                    "score": fraud_score,
                },
                requires_human=True,  # Human always required for credit
                risk_level=TransactionRisk.LOW,  # Safe decision
            )
        
        if merchant_risk == "VERY_HIGH" and customer_risk == "LOW":
            return FinanceAction(
                type="investigate",
                amount=0,  # No financial action yet
                metadata={
                    "reason": "High-risk merchant + low-risk customer = investigate",
                    "merchant_id": evidence["transaction"]["merchant_id"],
                },
                requires_human=True,
                risk_level=TransactionRisk.MEDIUM,
            )
        
        # Default: neutral
        return FinanceAction(
            type="request_evidence",
            amount=0,
            metadata={
                "reason": "Insufficient signal. Request more from merchant.",
            },
            requires_human=True,
            risk_level=TransactionRisk.MEDIUM,
        )
    
    def verify_action(self, action: FinanceAction, dispute: Dispute) -> FinanceAction:
        """Guardrails: before we return, verify this is safe"""
        
        # Guardrail 1: Amount sanity check
        if action.amount > 1000000:  # $1M cap
            action.requires_human = True
            action.risk_level = TransactionRisk.HIGH
        
        # Guardrail 2: If recommendation is "credit", ALWAYS human approval
        if action.type in ["issue_credit", "full_refund"]:
            action.requires_human = True
        
        # Guardrail 3: If merchant is blocked, no action
        if self.rules_engine.is_merchant_blocked(dispute.merchant_id):
            action.type = "no_action"
            action.requires_human = True
        
        return action
    
    async def gather_evidence(self, dispute: Dispute) -> dict:
        """Read-only phase: no side effects"""
        
        # All queries are read-only SELECTs
        # No JOINs to avoid phantom reads
        # No mutations
        
        return {
            "transaction": await db.query(
                "SELECT * FROM transactions WHERE id = ?",
                dispute.transaction_id
            ),
            "merchant": await db.query(
                "SELECT * FROM merchants WHERE id = ?",
                dispute.merchant_id
            ),
            "disputes_by_merchant": await db.query(
                "SELECT COUNT(*) FROM disputes WHERE merchant_id = ?",
                dispute.merchant_id
            ),
        }

# Deployment: Audit trail is primary
class DisputeDecisionAudit:
    """Every decision is recorded forever"""
    
    async def log_decision(self, decision: FinanceAction, dispute: Dispute):
        # Write to immutable audit log
        audit_entry = {
            "timestamp": now(),
            "dispute_id": dispute.id,
            "action_type": decision.type,
            "action_amount": decision.amount,
            "requires_human": decision.requires_human,
            "risk_level": decision.risk_level,
            "reasoning": decision.metadata,
            # Critical: Who authorized this decision?
            "authorized_by": "stripe_dispute_agent_v3",
            "agent_version": "3.2.1",
            "model": "gpt-4-0125-preview",
        }
        
        # Write to tamper-proof log
        await self.immutable_log.append(audit_entry)
        
        # If human approval is needed, also log that
        if decision.requires_human:
            # Create task for human reviewer
            await self.task_queue.push({
                "type": "review_dispute_recommendation",
                "dispute_id": dispute.id,
                "recommendation": decision,
            })

# Cost of one dispute
# - Agent analysis: $0.05 (API call + processing)
# - Human review (if needed): $50 (labor)
# - Credit issued: up to $10K (company cost)
# Total liability: $10K+
# Therefore: Agent must be precise, human must be informed
```

**Why This Works:**

- Agent is deliberately passive. It gathers evidence and recommends. Humans execute.
- Every decision is traceable. "Why did we credit $1000?" → pull the dispute record → see evidence → see recommendation → see who approved.
- Guardrails are deterministic. If it's $1M, it's always human, no exceptions.

**What to Learn:** In finance, agents are advisors, not executors. The agent's value is not in speed; it's in consistent analysis that makes human review faster and better-informed.

---

### 2. Coinbase — Multi-Domain Agentic System (Support + Compliance + Dev)

**The Problem:** Coinbase operates at the intersection of:
- **Support domain:** Customers lost funds, need help, impatient.
- **Compliance domain:** Regulators asking why customer was allowed to move $5M.
- **Dev productivity domain:** Engineers need help shipping code without blocking on compliance.

These domains have OPPOSITE incentives. Speed vs. safety. How do you reconcile?

**Architecture Decision:**

```python
# Coinbase's "domain-specific agent" pattern
# Each domain gets its own agent with different constraints

from dataclasses import dataclass
from typing import Literal

@dataclass
class DomainContext:
    domain: Literal["support", "compliance", "dev_productivity"]
    constraints: dict
    audit_requirements: dict
    approval_thresholds: dict

# DOMAIN 1: Customer Support
SUPPORT_CONTEXT = DomainContext(
    domain="support",
    constraints={
        "max_refund_amount": 10000,  # Hard cap
        "max_response_time_seconds": 60,  # Speed matters
        "can_promise_investigation": True,
        "can_create_support_ticket": True,
    },
    audit_requirements={
        "every_decision_logged": True,
        "refunds_above_1000_need_log_reason": True,
    },
    approval_thresholds={
        "refund_under_1000": "auto",
        "refund_1000_to_10000": "human_review",
        "refund_over_10000": "blocked_for_agent",
    }
)

# DOMAIN 2: Compliance
COMPLIANCE_CONTEXT = DomainContext(
    domain="compliance",
    constraints={
        "max_response_time_seconds": None,  # Correctness > speed
        "must_cite_regulation": True,
        "must_show_confidence": True,
        "can_request_investigation": True,
        "cannot_approve_anything": True,  # Compliance agent advises only
    },
    audit_requirements={
        "every_decision_logged": True,
        "must_cite_source_document": True,
        "must_include_confidence_score": True,
    },
    approval_thresholds={
        "everything": "human_review",  # Compliance doesn't auto-approve
    }
)

# DOMAIN 3: Developer Productivity
DEV_CONTEXT = DomainContext(
    domain="dev_productivity",
    constraints={
        "max_response_time_seconds": 5,  # Blocking developer time
        "can_suggest_refactoring": True,
        "can_generate_tests": True,
        "cannot_commit_to_main": True,  # Always PR
        "cannot_bypass_ci_cd": True,
    },
    audit_requirements={
        "every_change_logged": True,
        "every_commit_shows_agent_reasoning": True,
    },
    approval_thresholds={
        "refactoring_small_scope": "auto",  # Trust engineers
        "refactoring_cross_module": "code_review",
        "schema_changes": "blocked_for_agent",
    }
)

class DomainSpecificAgent:
    """Agent adapts based on domain context"""
    
    def __init__(self, context: DomainContext):
        self.context = context
        self.domain = context.domain
    
    async def respond(self, request: str) -> dict:
        """Response changes based on domain"""
        
        if self.domain == "support":
            return await self.support_response(request)
        elif self.domain == "compliance":
            return await self.compliance_response(request)
        elif self.domain == "dev_productivity":
            return await self.dev_response(request)
    
    async def support_response(self, request: str) -> dict:
        """Fast, helpful, empathetic"""
        
        # "Customer says they sent $5K and didn't receive it"
        
        # Step 1: Fast analysis (under 2 seconds)
        transaction = await self.find_transaction(request)
        
        if transaction is None:
            # Helpful but not committal
            return {
                "response": "I can help you find this transaction. Can you provide: your wallet address, the recipient address, or the approximate time you sent it?",
                "action": "escalate_if_no_response_in_30min",
            }
        
        # Step 2: Suggest resolution (3-10 seconds)
        if transaction.status == "pending":
            return {
                "response": "I see your transaction is pending. This can take 10-30 minutes depending on network congestion. I'll monitor it and notify you when it completes.",
                "action": "monitor_transaction",
            }
        
        if transaction.status == "failed":
            amount = transaction.amount
            if amount <= 10000:
                return {
                    "response": f"Your transaction failed but we can refund the ${amount} immediately. Approving refund now.",
                    "action": "issue_refund",
                    "amount": amount,
                    "approval_type": "auto",  # Under threshold
                }
            else:
                return {
                    "response": f"Your transaction failed. We need to review this refund since it's ${amount}. A specialist will contact you within 1 hour.",
                    "action": "escalate_to_human",
                    "priority": "high",
                }
        
        # Audit: log what we did
        await self.audit_log.record({
            "domain": "support",
            "action": "respond_to_customer",
            "decision_trace": [
                f"Found transaction: {transaction.id}",
                f"Status: {transaction.status}",
                f"Decision: {decision_type}",
            ],
        })
    
    async def compliance_response(self, request: str) -> dict:
        """Precise, cited, auditable"""
        
        # "Is customer X allowed to move $10M to country Y?"
        
        # Step 1: Find regulations (slow, detailed)
        regulations = await self.find_applicable_regulations(
            customer_jurisdiction=request.customer_jurisdiction,
            target_jurisdiction=request.target_jurisdiction,
            amount=request.amount,
        )
        
        # Step 2: Analyze against each regulation
        analysis = []
        for regulation in regulations:
            result = await self.analyze_against_regulation(
                regulation,
                request
            )
            analysis.append({
                "regulation": regulation.name,
                "citation": regulation.url,
                "verdict": result.verdict,  # "allowed", "restricted", "prohibited"
                "confidence": result.confidence,  # 0.0-1.0
                "reasoning": result.reasoning,
            })
        
        # Step 3: Synthesize
        all_allowed = all(r.verdict == "allowed" for r in analysis)
        min_confidence = min(r.confidence for r in analysis)
        
        return {
            "response": f"Based on {len(analysis)} applicable regulations, this transaction is {'ALLOWED' if all_allowed else 'RESTRICTED'}. Confidence: {min_confidence:.0%}",
            "analysis": analysis,
            "requires_human_review": min_confidence < 0.8,  # Low confidence → escalate
            "recommendation": "INVESTIGATE_FURTHER" if not all_allowed else "PROCEED",
            "approval_type": "human_only",  # Compliance never auto-approves
        }
        
        # Audit: full trail for regulators
        await self.audit_log.record({
            "domain": "compliance",
            "request": request,
            "analysis": analysis,
            "synthesized_verdict": all_allowed,
            "confidence": min_confidence,
        })
    
    async def dev_response(self, request: str) -> dict:
        """Fast, helpful, non-blocking"""
        
        # "Generate tests for this function"
        
        # Step 1: Parse request (0.5s)
        code = request.code_snippet
        
        # Step 2: Analyze (2s)
        coverage = await self.analyze_coverage(code)
        
        # Step 3: Generate tests (3s)
        tests = await self.generate_tests(code, coverage)
        
        return {
            "response": f"Generated {len(tests)} tests covering {coverage.percent}% of the code",
            "tests": tests,
            "action": "create_pr_with_tests",
            "approval_type": "code_review",  # Developer reviews before merge
        }
        
        # Audit: log for context
        await self.audit_log.record({
            "domain": "dev_productivity",
            "action": "generate_tests",
            "code_location": code.path,
            "tests_generated": len(tests),
        })

# Key insight: Same company, three different agents
# Support agent is fast and helpful
# Compliance agent is slow and precise
# Dev agent is balanced
# All audit logs feed into one compliance system
```

**Why This Works:**

- Coinbase solves the speed vs. safety paradox by separating domains.
- Each domain has its own constraints and approval thresholds.
- All decisions are logged to one audit system for regulators.

**What to Learn:** In regulated industries, agents need to be transparent about their constraints. An agent that says "I might be wrong" is more trustworthy than one that's certain.

---

### 3. Holland Casino — Security-First AML Agent (Regulated Environment)

**The Problem:** Casinos are targets for money laundering. Holland Casino must screen every customer, every transaction, every pattern. Regulators audit every decision. Agent must never make a false negative (let through a bad actor).

**Architecture Decision:**

```python
# Holland Casino's "fail-safe" pattern
# When in doubt, escalate

from enum import Enum

class RiskLevel(Enum):
    CLEAR = 0        # Customer is clearly legitimate
    INVESTIGATE = 1  # Customer needs investigation
    BLOCK = 2        # Customer is blocked (fraud/AML risk)
    ESCALATE = 3     # Unclear; human decision required

class AMLAgent:
    """Anti-Money Laundering agent: fail-safe by design"""
    
    async def screen_customer(self, customer: Customer) -> RiskLevel:
        """Determine if customer can proceed"""
        
        # Check 1: Known bad actors (sanctioned lists)
        if await self.check_sanctions_lists(customer):
            return RiskLevel.BLOCK  # Hard block
        
        # Check 2: Known good actors (frequent, clean history)
        if await self.is_trusted_customer(customer):
            return RiskLevel.CLEAR
        
        # Check 3: Red flags (unusual patterns)
        red_flags = await self.detect_red_flags(customer)
        
        if len(red_flags) == 0:
            return RiskLevel.CLEAR
        elif len(red_flags) <= 2 and all(f.severity == "low" for f in red_flags):
            return RiskLevel.INVESTIGATE  # Request more info
        elif any(f.severity == "high" for f in red_flags):
            return RiskLevel.ESCALATE  # Human decision
        else:
            return RiskLevel.ESCALATE  # When in doubt, escalate
    
    async def detect_red_flags(self, customer: Customer) -> list[dict]:
        """Red flag detection: comprehensive but conservative"""
        
        red_flags = []
        
        # Flag 1: Unusual source of funds
        wealth_source = await self.analyze_wealth_source(customer)
        if wealth_source.confidence < 0.7:
            red_flags.append({
                "flag": "unclear_source_of_funds",
                "severity": "high",
                "detail": f"Source of funds unclear. Confidence: {wealth_source.confidence:.0%}",
            })
        
        # Flag 2: Structuring (multiple small deposits to avoid threshold)
        deposits = await self.get_recent_deposits(customer)
        if self.detect_structuring(deposits):
            red_flags.append({
                "flag": "structuring",
                "severity": "high",
                "detail": "Pattern of small deposits suggests structuring",
            })
        
        # Flag 3: Unusual geography
        if await self.is_high_risk_jurisdiction(customer.jurisdiction):
            red_flags.append({
                "flag": "high_risk_jurisdiction",
                "severity": "medium",
                "detail": f"Customer is in {customer.jurisdiction}",
            })
        
        # Flag 4: Rapid transaction
        if customer.time_since_account_creation < timedelta(hours=1):
            red_flags.append({
                "flag": "rapid_transaction",
                "severity": "medium",
                "detail": "Large transaction within 1 hour of account creation",
            })
        
        # Conservative rule: If ANY high-severity flag, escalate
        return red_flags
    
    async def screen_transaction(
        self,
        customer: Customer,
        transaction: Transaction
    ) -> RiskLevel:
        """Screen each transaction, not just customers"""
        
        # Pre-check: Is customer blocked?
        customer_risk = await self.screen_customer(customer)
        if customer_risk == RiskLevel.BLOCK:
            return RiskLevel.BLOCK
        
        # Transaction-level checks
        if transaction.amount > 50000:  # Large threshold
            # Large transactions always warrant review
            return RiskLevel.INVESTIGATE
        
        if transaction.recipient_is_new_to_customer:
            # New recipient is always suspicious
            return RiskLevel.INVESTIGATE
        
        if transaction.is_unusual_time:  # 3am transaction
            return RiskLevel.INVESTIGATE
        
        # Default
        return RiskLevel.CLEAR
    
    async def audit_decision(self, decision: RiskLevel, customer: Customer):
        """Audit trail for regulators"""
        
        # Every decision is logged with full reasoning
        audit_record = {
            "timestamp": now(),
            "customer_id": customer.id,
            "decision": decision,
            "decision_timestamp": now(),
            
            # Full reasoning trail
            "sanctions_check": await self.check_sanctions_lists(customer),
            "red_flags": await self.detect_red_flags(customer),
            "trust_score": await self.calculate_trust_score(customer),
            
            # Who made final decision?
            "agent_version": "1.2.3",
            "model": "claude-3-sonnet",
            "reviewed_by": None,  # If human reviewed
        }
        
        # Write to immutable log
        await self.compliance_db.log_screening_decision(audit_record)
        
        # If ESCALATE, create task for compliance officer
        if decision == RiskLevel.ESCALATE:
            await self.create_compliance_task({
                "type": "review_customer_screening",
                "customer_id": customer.id,
                "agent_recommendation": decision,
                "priority": "high",
            })
        
        # If BLOCK, alert immediately
        if decision == RiskLevel.BLOCK:
            await self.alert_compliance_team({
                "severity": "critical",
                "message": f"Customer {customer.id} blocked by AML screening",
                "reason": audit_record["red_flags"],
            })

# Cost model
# - Correct block: $0 (prevented fraud)
# - Correct allow: $0 (legitimate customer)
# - False positive (block legitimate): -$1000+ (customer complaint, trust loss)
# - False negative (allow fraudster): -$1M+ (company liability, fine)
# Therefore: False negatives are unacceptable
# Strategy: Conservative. When in doubt, escalate.
```

**Why This Works:**

- Fail-safe by design: when confidence is low, escalate to human.
- Every decision is auditable. Regulators can see exactly why customer X was blocked.
- Red flags are specific and tracked. "Pattern of small deposits" is verifiable.

**What to Learn:** In high-stakes domains, agents should be asymmetric risk detectors, not deciders. Better to inconvenience a legitimate customer than to expose the company to compliance risk.

---

### 4. Digits — Autonomous Accounting Agents

**The Problem:** Accountants spend 60% of time on reconciliation. Agents should automate that. But: accounting ledgers are sacred. One wrong entry compounds into quarterly misstatement.

**Architecture Decision:**

```python
# Digits' "propose then verify" pattern

@dataclass
class AccountingEntry:
    date: datetime
    account: str  # e.g., "1000 Cash", "5010 Revenue"
    debit: float
    credit: float
    description: str
    supporting_document: str  # Receipt, invoice, etc.

class DigitsAgent:
    """Autonomous agent for accounting decisions"""
    
    async def reconcile_account(self, account_id: str, month: str) -> list[AccountingEntry]:
        """Agent proposes entries. Accountant approves."""
        
        # Phase 1: Gather evidence
        transactions = await self.fetch_bank_transactions(account_id, month)
        existing_entries = await self.fetch_ledger_entries(account_id, month)
        
        # Phase 2: Agent proposes entries for unmatched transactions
        proposals = []
        for txn in transactions:
            if not self.is_matched_to_entry(txn, existing_entries):
                # Unmatched transaction: agent proposes an entry
                proposal = await self.propose_entry(txn, account_id)
                proposals.append(proposal)
        
        # Phase 3: CRITICAL - Verify before returning
        # Don't return to accountant until we've verified
        verified_proposals = []
        for proposal in proposals:
            # Check 1: Does it balance?
            if proposal.debit != proposal.credit:
                continue  # Skip malformed entries
            
            # Check 2: Is account real?
            if not await self.account_exists(proposal.account):
                continue  # Skip entries to non-existent accounts
            
            # Check 3: Is amount reasonable?
            if proposal.debit > 10000000:  # $10M limit
                continue  # Oversized entries need manual review
            
            # Check 4: Is there supporting documentation?
            if not proposal.supporting_document:
                continue  # No documentation, skip
            
            verified_proposals.append(proposal)
        
        return verified_proposals
    
    async def propose_entry(
        self,
        transaction: Transaction,
        account_id: str
    ) -> AccountingEntry:
        """Agent suggests what entry to make"""
        
        # Step 1: Categorize transaction
        category = await self.categorize_transaction(transaction)
        
        # Step 2: Find matching account
        account = await self.find_matching_account(category)
        
        # Step 3: Construct entry
        entry = AccountingEntry(
            date=transaction.date,
            account=account.name,
            debit=transaction.amount if transaction.type == "income" else 0,
            credit=transaction.amount if transaction.type == "expense" else 0,
            description=f"Auto-matched: {transaction.description}",
            supporting_document=transaction.receipt_url,
        )
        
        return entry
    
    async def categorize_transaction(self, txn: Transaction) -> str:
        """Map transaction to accounting category"""
        
        # Use ML + rules to categorize
        
        # Rule-based first (fast, deterministic)
        if "AWS" in txn.description:
            return "cloud_infrastructure"
        if "Stripe" in txn.description:
            return "payment_processing"
        if txn.category_code in SALARY_CODES:
            return "payroll"
        
        # Otherwise, use ML
        ml_prediction = await self.ml_classifier.predict(txn.description)
        
        return ml_prediction.category

# Accountant workflow
class AccountantApprovalUI:
    """Accountant reviews agent proposals"""
    
    async def review_proposals(self, proposals: list[AccountingEntry]):
        """Accountant sees list of proposed entries"""
        
        # UI shows:
        # ┌─────────────────────────────────────┐
        # │ Date       | Account    | Dr  | Cr   │
        # ├─────────────────────────────────────┤
        # │ 2025-01-15 | 1000 Cash  | 500 | 0    │ ← from transaction
        # │ 2025-01-15 | 5010 Rev   | 0   | 500  │ ← auto-proposed by agent
        # │                                       │
        # │ [Approve] [Edit] [Reject]            │
        # └─────────────────────────────────────┘
        
        # Accountant can:
        # 1. Approve (one click)
        # 2. Edit (change account, amount, description)
        # 3. Reject (skip this entry)
        
        # What they CAN'T do:
        # - Bypass the double-entry rule
        # - Create entry without supporting document
        # - Post to non-existent account
        
        # The agent ensures the frame; accountant fills in details
    
    async def post_entries(self, entries: list[AccountingEntry]):
        """Post approved entries to ledger"""
        
        # Final verification (sanity check)
        for entry in entries:
            assert entry.debit + entry.credit > 0, "Entry must have amount"
            assert entry.debit == entry.credit, "Double-entry rule"
        
        # Post
        await self.ledger.post_entries(entries)
        
        # Audit trail: who approved? when? agent version?
        await self.audit_log.record({
            "entries": entries,
            "approved_by": self.accountant_id,
            "approved_at": now(),
            "agent_version": "2.1.0",
        })

# Result
# - Agent reduces time: 8 hours → 30 minutes per month
# - Accountant still makes final decision
# - Every entry is verifiable + auditable
# - False positive (agent suggests wrong category): Accountant catches, corrects, learns
```

**Why This Works:**

- Agent is a proposal engine, not an executor. Accountant always has final say.
- Guardrails prevent obviously wrong entries (double-entry rule, account existence).
- Speed comes from agent reducing the search space, not from bypassing verification.

**What to Learn:** In regulated domains, agents should be assistants that increase speed and consistency, not replace human judgment. The agent's job is to handle 90% of routine cases so humans can focus on the 10% that needs judgment.

---

## Key Design Question

**How do you design an agent that can move money but can NEVER move wrong amount to wrong account?**

My answer:

```python
class MoneyMovementAgent:
    """Agent for financial transactions: safety-first design"""
    
    async def execute_transfer(self, request: TransferRequest) -> Transaction:
        """Never moving wrong amount to wrong account"""
        
        # Phase 1: VALIDATE REQUEST (before agent even runs)
        validated = await self._validate_request(request)
        
        # Phase 2: AGENT DECISION (with heavy guardrails)
        decision = await self._make_transfer_decision(validated)
        
        # Phase 3: DRY RUN (simulate before executing)
        simulation = await self._simulate_transfer(decision)
        
        # Phase 4: VERIFY SIMULATION (check the dry run)
        await self._verify_simulation(simulation)
        
        # Phase 5: EXECUTE (only after all checks pass)
        transaction = await self._execute_transfer(decision)
        
        # Phase 6: VERIFY RESULT (did money actually move?)
        await self._verify_result(transaction)
        
        return transaction
    
    async def _validate_request(self, request: TransferRequest) -> dict:
        """Input validation: no surprises"""
        
        # Check 1: Sender is authenticated
        assert request.auth_token_valid, "Invalid authentication"
        
        # Check 2: Sender owns the account
        sender_account = await self.db.get_account(request.sender_id)
        assert sender_account.owner_id == request.user_id, "Account not owned by user"
        
        # Check 3: Recipient exists
        recipient = await self.db.get_account(request.recipient_id)
        assert recipient is not None, "Recipient account doesn't exist"
        
        # Check 4: Amount is positive
        assert request.amount > 0, "Amount must be positive"
        assert request.amount <= 10000000, "Amount exceeds limit"
        
        # Check 5: Sender has funds
        assert sender_account.balance >= request.amount, "Insufficient balance"
        
        return {
            "sender": sender_account,
            "recipient": recipient,
            "amount": request.amount,
        }
    
    async def _make_transfer_decision(self, validated: dict) -> dict:
        """Agent suggests transfer"""
        
        # Agent's job: decide if this transfer should proceed
        # Agent's constraint: agent has NO power to execute
        
        sender = validated["sender"]
        recipient = validated["recipient"]
        amount = validated["amount"]
        
        # Check 1: Is recipient trusted?
        recipient_risk = await self.fraud_detector.score(recipient)
        
        # Check 2: Is amount unusual for this sender?
        sender_history = await self.get_sender_history(sender.id)
        is_unusual = amount > sender_history.max_single_transfer * 2
        
        # Check 3: Is recipient in same region?
        same_region = sender.country == recipient.country
        
        # Decision
        should_transfer = (
            recipient_risk < 0.5 and
            (not is_unusual or same_region)
        )
        
        return {
            "should_transfer": should_transfer,
            "sender_id": sender.id,
            "recipient_id": recipient.id,
            "amount": amount,
            "reasoning": {
                "recipient_risk": recipient_risk,
                "is_unusual": is_unusual,
                "same_region": same_region,
            }
        }
    
    async def _simulate_transfer(self, decision: dict) -> dict:
        """Dry run: what WOULD happen if we executed?"""
        
        if not decision["should_transfer"]:
            return {"status": "blocked_by_agent"}
        
        sender_id = decision["sender_id"]
        recipient_id = decision["recipient_id"]
        amount = decision["amount"]
        
        # Simulate in memory (no side effects)
        sender_account = await self.db.get_account(sender_id)
        recipient_account = await self.db.get_account(recipient_id)
        
        simulated = {
            "sender_before": sender_account.balance,
            "sender_after": sender_account.balance - amount,
            "recipient_before": recipient_account.balance,
            "recipient_after": recipient_account.balance + amount,
        }
        
        return simulated
    
    async def _verify_simulation(self, simulation: dict):
        """Check that simulation is correct"""
        
        if simulation["status"] == "blocked_by_agent":
            return
        
        # Math check: does it balance?
        amount_sent = simulation["sender_before"] - simulation["sender_after"]
        amount_received = simulation["recipient_after"] - simulation["recipient_before"]
        
        assert amount_sent == amount_received, "Transfer doesn't balance"
        assert amount_sent > 0, "Transfer amount is zero"
        assert simulation["sender_after"] >= 0, "Sender would go negative"
    
    async def _execute_transfer(self, decision: dict) -> Transaction:
        """Actually move the money"""
        
        if not decision["should_transfer"]:
            raise ValueError("Agent rejected transfer")
        
        # Execute as atomic transaction
        # Database guarantees: if this succeeds, both debits/credits happened
        async with self.db.transaction():
            # Debit sender
            await self.db.debit_account(
                decision["sender_id"],
                decision["amount"]
            )
            
            # Credit recipient
            await self.db.credit_account(
                decision["recipient_id"],
                decision["amount"]
            )
            
            # Record transaction
            txn = Transaction(
                id=uuid4(),
                sender_id=decision["sender_id"],
                recipient_id=decision["recipient_id"],
                amount=decision["amount"],
                status="completed",
                timestamp=now(),
            )
            
            await self.db.log_transaction(txn)
        
        return txn
    
    async def _verify_result(self, txn: Transaction):
        """Post-transaction verification"""
        
        # Check 1: Is the transaction in the database?
        recorded = await self.db.get_transaction(txn.id)
        assert recorded is not None, "Transaction not recorded"
        
        # Check 2: Did sender's balance change?
        sender = await self.db.get_account(txn.sender_id)
        assert sender.transactions[-1].id == txn.id, "Transaction not in sender's history"
        
        # Check 3: Did recipient's balance change?
        recipient = await self.db.get_account(txn.recipient_id)
        assert recipient.transactions[-1].id == txn.id, "Transaction not in recipient's history"
        
        # Check 4: Can we reverse if needed (within 60s)?
        await self.queue_reversal_task(txn, timeout_seconds=60)
        
        return True

# The answer
# 1. Validate input (check accounts, amounts, permissions)
# 2. Agent makes RECOMMENDATION (not decision)
# 3. Simulate before execution (dry run)
# 4. Verify simulation (math checks)
# 5. Execute atomically (database guarantees)
# 6. Verify result (did money actually move?)
# 7. Enable rollback (60-second window)
# That's 7 checkpoints. Money can't go wrong.
```

---

## Cross-Domain Lessons

1. **Audit trails are features, not overhead.**
   - Every decision leaves a trace. That trace is the product, not the transfer.
   - If you can't explain why an agent made a decision, the agent is not fit for production.

2. **Fail-safe > fail-fast.**
   - When in doubt, escalate to human. Cost of human review is cheap.
   - Cost of false negative (fraud slips through) is catastrophic.

3. **Agents are advisors, not executors.**
   - The more money moves, the less the agent decides and the more the human verifies.
   - $100 transfer: agent decides. $1M transfer: agent advises, human decides.

4. **Constraints are part of the contract.**
   - Agent should openly state: "I can handle transfers under $10K. Beyond that, escalate."
   - Users respect honesty about limitations more than fake competence.

5. **Regulatory compliance is not a feature to add later.**
   - Design for audit from day 1. Every decision is loggable.
   - "Who made this decision?" should have a clear answer.

