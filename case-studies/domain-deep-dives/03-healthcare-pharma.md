# Healthcare / Pharma: Agents That Augment Doctors (Not Replace)

## Domain Constraints

Healthcare is constrained by patient safety, not just regulation. An LLM hallucinating a drug interaction isn't a bug report; it's a life-or-death situation.

**The immutable constraints:**

- **Patient safety is non-negotiable.** The agent's job is to augment human judgment, not replace it. A doctor can override the agent, but the agent must never make unwarranted claims.
- **Explainability is mandatory.** "Because the model said so" is not medical reasoning. Doctors need to see sources, evidence, confidence scores. Black-box AI in healthcare is malpractice.
- **FDA compliance shapes everything.** If your agent influences treatment decisions, it's a medical device and requires FDA approval. That takes 2-3 years and costs millions.
- **Data is sacred.** HIPAA violations are criminal. Patient data cannot be used to improve models without explicit consent. No casual logging.

---

## Architecture Focus

The pattern across healthcare companies isn't "smarter agents". It's **verification-driven design with clinical validation**.

```
┌──────────────────────────────────┐
│ Doctor + Patient Context         │
│ (symptoms, history, meds, labs)  │
└────────────┬─────────────────────┘
             │
    ┌────────▼────────┐
    │ Clinical Agent  │
    │ (LLM + Rules)   │
    └────────┬────────┘
             │
    ┌────────▼────────────────────────────┐
    │ Evidence Retrieval                   │
    │ - PubMed citations                   │
    │ - Treatment guidelines (AMA, NHS)    │
    │ - Patient safety database            │
    └────────┬────────────────────────────┘
             │
    ┌────────▼────────────────────────────┐
    │ Confidence + Attribution             │
    │ - Source for every claim             │
    │ - Confidence score (0.0-1.0)         │
    │ - Uncertainty quantification         │
    └────────┬────────────────────────────┘
             │
    ┌────────▼────────────────────────────┐
    │ Doctor Review + Override             │
    │ - Doctor can reject recommendation   │
    │ - Doctor can see full evidence       │
    │ - Doctor documents their decision    │
    └────────┬────────────────────────────┘
             │
    ┌────────▼────────────────────────────┐
    │ Patient Safety Monitoring            │
    │ - Track outcomes                     │
    │ - Detect adverse events              │
    │ - Continuous model improvement       │
    └──────────────────────────────────────┘
```

**Key principle:** Doctor is always in the loop. Agent handles information gathering and synthesis. Doctor handles judgment.

---

## Case Studies: Architecture + Design Decisions

### 1. Medable — Clinical Trial Agentic AI Platform

**The Problem:** Clinical trials involve hundreds of sites, thousands of patients, millions of data points. Agents could speed up enrollment, screening, and monitoring. But: one missed adverse event = trial failure + potential patient harm + regulatory action.

**Architecture Decision:**

```python
# Medable's "verification at every gate" pattern

from dataclasses import dataclass
from enum import Enum

class TrialPhase(Enum):
    SCREENING = "screening"      # Identify eligible patients
    ENROLLMENT = "enrollment"    # Recruit and consent
    MONITORING = "monitoring"    # Track safety + compliance
    ANALYSIS = "analysis"        # Compute results

@dataclass
class PatientScreening:
    """Agent screens patient for trial eligibility"""
    patient_id: str
    inclusion_criteria: list[str]  # Must have all
    exclusion_criteria: list[str]  # Must have none
    agent_recommendation: str      # "eligible" or "ineligible"
    confidence: float              # 0.0-1.0
    evidence: list[str]            # Why? (EHR references)
    requires_manual_review: bool   # If confidence low

class MedableTrial:
    """Trial orchestration with safety gates"""
    
    async def screen_patient(
        self,
        patient_id: str,
        trial_id: str
    ) -> PatientScreening:
        """Can patient enroll in trial?"""
        
        # Phase 1: Load patient EHR
        ehr = await self.get_ehr(patient_id)
        
        # Phase 2: Load trial criteria
        trial = await self.get_trial(trial_id)
        
        # Phase 3: Agent evaluates inclusion
        screening = await self._evaluate_eligibility(ehr, trial)
        
        # Phase 4: CRITICAL - Verify before releasing to coordinator
        if screening.confidence < 0.8:
            screening.requires_manual_review = True
        
        # Phase 5: Manual review if needed
        if screening.requires_manual_review:
            # Clinical coordinator reviews EHR + agent reasoning
            coordinator_decision = await self.route_to_coordinator(
                screening, ehr, trial
            )
            screening.agent_recommendation = coordinator_decision
        
        return screening
    
    async def _evaluate_eligibility(
        self,
        ehr: dict,
        trial: dict
    ) -> PatientScreening:
        """Agent: does patient meet criteria?"""
        
        evidence = []
        confidence_signals = []
        
        # Inclusion 1: Age 18-65
        age = ehr["demographics"]["age"]
        if 18 <= age <= 65:
            evidence.append(f"Age {age} is within 18-65 range")
            confidence_signals.append(1.0)
        else:
            evidence.append(f"Age {age} is outside 18-65 range")
            confidence_signals.append(0.0)
        
        # Inclusion 2: Diagnosed with condition
        diagnosis = ehr["conditions"]
        has_condition = any(c in diagnosis for c in trial.target_conditions)
        if has_condition:
            evidence.append(f"Patient has {trial.target_conditions[0]}")
            confidence_signals.append(1.0)
        else:
            evidence.append(f"No diagnosis found in EHR for {trial.target_conditions}")
            confidence_signals.append(0.0)
        
        # Inclusion 3: Lab results in range
        labs = ehr["lab_results"][-1]  # Most recent
        lab_in_range = labs["creatinine"] < 1.5
        if lab_in_range:
            evidence.append(f"Creatinine {labs['creatinine']} is acceptable")
            confidence_signals.append(1.0)
        else:
            evidence.append(f"Creatinine {labs['creatinine']} is elevated")
            confidence_signals.append(0.0)
        
        # Exclusion 1: Pregnancy
        is_pregnant = ehr["pregnancy_status"] == "pregnant"
        if is_pregnant:
            evidence.append("Patient is pregnant (exclusion)")
            return PatientScreening(
                patient_id=ehr["id"],
                inclusion_criteria=trial.inclusion,
                exclusion_criteria=trial.exclusion,
                agent_recommendation="ineligible",
                confidence=1.0,  # Clear exclusion
                evidence=evidence,
                requires_manual_review=False,
            )
        
        # Exclusion 2: Active malignancy
        has_malignancy = any(c == "malignancy" for c in ehr["conditions"])
        if has_malignancy:
            evidence.append("Active malignancy (exclusion)")
            return PatientScreening(
                patient_id=ehr["id"],
                inclusion_criteria=trial.inclusion,
                exclusion_criteria=trial.exclusion,
                agent_recommendation="ineligible",
                confidence=1.0,  # Clear exclusion
                evidence=evidence,
                requires_manual_review=False,
            )
        
        # Synthesize
        all_included = all(cs == 1.0 for cs in confidence_signals[:3])
        
        recommendation = "eligible" if all_included else "ineligible"
        avg_confidence = sum(confidence_signals) / len(confidence_signals)
        
        return PatientScreening(
            patient_id=ehr["id"],
            inclusion_criteria=trial.inclusion,
            exclusion_criteria=trial.exclusion,
            agent_recommendation=recommendation,
            confidence=avg_confidence,
            evidence=evidence,
            requires_manual_review=avg_confidence < 0.8,
        )

# Coordinator workflow
class TrialCoordinator:
    """Coordinator reviews agent recommendations"""
    
    async def review_screening(
        self,
        screening: PatientScreening,
        ehr: dict
    ) -> str:
        """Human makes final decision"""
        
        # UI shows:
        # ┌──────────────────────────────────┐
        # │ Patient: John Doe                │
        # │ DOB: 1/15/1960 (64 years)        │
        # │                                  │
        # │ Agent recommendation: ELIGIBLE   │
        # │ Confidence: 85%                  │
        # │                                  │
        # │ Evidence:                        │
        # │ - Age 64 is within 18-65 range   │
        # │ - Diagnosis: Type 2 Diabetes     │
        # │ - Creatinine 1.2 is acceptable   │
        # │ - Not pregnant                   │
        # │ - No active malignancy           │
        # │                                  │
        # │ [Agree] [Disagree - why?]       │
        # └──────────────────────────────────┘
        
        # Coordinator can: agree (1-click) or override with reason
        
        user_decision = await self.get_user_decision()  # "agree" or "override"
        
        if user_decision == "agree":
            final_decision = screening.agent_recommendation
            override_reason = None
        else:
            # Coordinator overrides
            final_decision = await self.ask_for_reason("Why do you disagree?")
            override_reason = final_decision
        
        # Log: CRITICAL - Who made decision? Agent or human?
        await self.audit_log.record({
            "patient_id": screening.patient_id,
            "trial_id": self.trial_id,
            "agent_recommendation": screening.agent_recommendation,
            "agent_confidence": screening.confidence,
            "coordinator_decision": final_decision,
            "coordinator_override_reason": override_reason,
            "coordinator_id": self.coordinator_id,
            "timestamp": now(),
        })
        
        return final_decision

# Safety monitoring
class AdverseEventDetection:
    """Continuous monitoring during trial"""
    
    async def monitor_enrolled_patients(self, trial_id: str):
        """Watch for adverse events"""
        
        enrolled_patients = await self.get_enrolled_patients(trial_id)
        
        for patient in enrolled_patients:
            ehr = await self.get_latest_ehr(patient.id)
            
            # Check 1: Has patient reported new symptoms?
            new_symptoms = await self.detect_new_symptoms(ehr)
            
            # Check 2: Have labs changed dangerously?
            lab_changes = await self.detect_lab_anomalies(ehr)
            
            # Check 3: Is patient taking prohibited medications?
            prohibited_meds = await self.check_medication_interactions(ehr)
            
            if new_symptoms or lab_changes or prohibited_meds:
                # ALERT: Potential adverse event
                await self.alert_site_investigator({
                    "patient_id": patient.id,
                    "event_type": "potential_adverse_event",
                    "new_symptoms": new_symptoms,
                    "lab_changes": lab_changes,
                    "prohibited_meds": prohibited_meds,
                })
                
                # Escalate if serious
                if lab_changes.severity == "critical":
                    await self.escalate_to_principal_investigator(patient.id)
```

**Why This Works:**

- Agent identifies eligible patients, but coordinator approves.
- Every decision is logged with agent confidence and coordinator override reason.
- Safety monitoring is continuous. Adverse events trigger alerts, not just analysis.

**What to Learn:** In clinical settings, agents should reduce cognitive load on coordinators, not replace their judgment. The agent's value is consistency (it evaluates every patient the same way), not correctness.

---

### 2. AstraZeneca — Enterprise Platform Across 21 Countries

**The Problem:** AstraZeneca operates in 21 countries, each with different regulations, languages, treatment guidelines. Building one agent per country is unmaintainable. How do you scale?

**Architecture Decision:**

```python
# AstraZeneca's "locale-aware agent" pattern

from dataclasses import dataclass

@dataclass
class LocaleContext:
    country: str
    language: str
    regulatory_body: str  # EMA, FDA, PMDA, etc.
    treatment_guidelines: str  # Which version?
    cultural_considerations: dict

class MultiCountryAgent:
    """Agent that respects local context"""
    
    def __init__(self):
        # Load guidelines for all 21 countries
        self.guidelines = {
            "US": self._load_fda_guidelines(),
            "EU": self._load_ema_guidelines(),
            "UK": self._load_mhra_guidelines(),
            "Japan": self._load_pmda_guidelines(),
            # ... etc
        }
    
    async def recommend_treatment(
        self,
        patient: dict,
        country: str,
        language: str,
    ) -> dict:
        """Recommendation changes by country"""
        
        # Step 1: Load locale context
        context = self.guidelines[country]
        
        # Step 2: Patient info (same across all countries)
        age = patient["age"]
        diagnosis = patient["diagnosis"]
        comorbidities = patient["comorbidities"]
        
        # Step 3: Country-specific treatment
        # Example: Drug A is approved in US/EU but not Japan
        
        if country == "US":
            # Use FDA-approved treatment
            recommendation = await self._recommend_us_treatment(patient, context)
        elif country == "EU":
            # Use EMA-approved treatment
            recommendation = await self._recommend_eu_treatment(patient, context)
        elif country == "Japan":
            # Use PMDA-approved treatment (different options)
            recommendation = await self._recommend_japan_treatment(patient, context)
        
        # Step 4: Localize response (language)
        if language == "ja":
            recommendation = await self._translate_to_japanese(recommendation)
        elif language == "de":
            recommendation = await self._translate_to_german(recommendation)
        
        return recommendation
    
    def _load_fda_guidelines(self) -> dict:
        """Load FDA treatment guidelines for US"""
        return {
            "approved_drugs": ["Drug A", "Drug B", "Drug C"],
            "contraindications": {
                "Drug A": ["Pregnancy", "Renal impairment"],
            },
            "standard_protocols": "FDA_APPROVED_2024",
        }
    
    def _load_pmda_guidelines(self) -> dict:
        """Load PMDA guidelines for Japan"""
        # PMDA might approve different drugs or different doses
        return {
            "approved_drugs": ["Drug A", "Drug D"],  # Note: no Drug C
            "contraindications": {
                "Drug A": ["Pregnancy", "Hepatic impairment"],  # Different!
            },
            "standard_protocols": "PMDA_APPROVED_2024",
            "cultural_notes": {
                "geriatric": "Japanese patients >75 often prefer lower doses",
            }
        }

# Deployment model
class GlobalDeployment:
    """Deploy once, localize everywhere"""
    
    def __init__(self):
        # One codebase, many configurations
        self.agent = MultiCountryAgent()
        self.endpoints = {}
    
    async def setup(self):
        """Wire up endpoints for all 21 countries"""
        
        countries = [
            "US", "UK", "Germany", "France", "Spain",
            "Japan", "Australia", "Canada", "Brazil", "India",
            # ... 11 more
        ]
        
        for country in countries:
            # Create endpoint
            self.endpoints[country] = FastAPI()
            
            @self.endpoints[country].post(f"/{country}/recommend")
            async def recommend(request: dict):
                return await self.agent.recommend_treatment(
                    request["patient"],
                    country=country,
                    language=request.get("language", self._default_language(country))
                )
            
            # This endpoint respects COUNTRY regulations automatically
            # No custom code per country
    
    def _default_language(self, country: str) -> str:
        """Default language for each country"""
        mapping = {
            "US": "en",
            "UK": "en",
            "Germany": "de",
            "France": "fr",
            "Japan": "ja",
        }
        return mapping.get(country, "en")

# Result
# - Same agent code runs everywhere
# - Different outputs per country (because guidelines differ)
# - 1000+ users across 21 countries
# - One model update pushes to all countries automatically
# - Configuration is version-controlled
```

**Why This Works:**

- Locale awareness is built into the agent, not bolted on.
- Different countries get different outputs (because medicine is different), same codebase.
- Updates are simple: new guideline → update config → rollout.

**What to Learn:** Global systems need to be locale-aware from architecture time, not patched later. Regulations are not obstacles; they're inputs to the system design.

---

### 3. Novartis — AI for Clinical Trial Transformation

**The Problem:** Clinical trials are slow (10 years average). Agents could speed patient recruitment, reduce dropout rates, and improve data quality. But: patient privacy is sacred.

**Architecture Decision:**

```python
# Novartis' "differential privacy" pattern
# Patient data stays in EHR; agent works with aggregates

@dataclass
class AggregatePatientData:
    """Agent sees averages, not individuals"""
    site_id: str
    enrollment_rate_per_week: float
    dropout_rate: float
    protocol_deviation_rate: float
    safety_event_rate: float
    demographic_summary: dict  # Aggregates only

class DifferentiallyPrivateAgent:
    """Agent learns from data without seeing individuals"""
    
    async def optimize_enrollment(
        self,
        trial_id: str,
        sites: list[str]
    ) -> dict:
        """Improve enrollment without accessing patient names"""
        
        recommendations = {}
        
        for site_id in sites:
            # Agent sees AGGREGATE data only
            aggregates = await self.get_aggregates(trial_id, site_id)
            
            # Analyze aggregates
            if aggregates.dropout_rate > 0.20:  # >20% dropout
                recommendations[site_id] = {
                    "action": "improve_retention",
                    "reason": f"Dropout rate {aggregates.dropout_rate:.0%}",
                    "suggestions": [
                        "Add support coordinator",
                        "Increase visit flexibility",
                        "Improve communication",
                    ]
                }
            
            if aggregates.enrollment_rate_per_week < 2:  # <2 patients/week
                recommendations[site_id]["action"] = "improve_recruitment"
                recommendations[site_id]["suggestions"].append(
                    "Screen more broadly"
                )
        
        return recommendations
    
    async def get_aggregates(
        self,
        trial_id: str,
        site_id: str
    ) -> AggregatePatientData:
        """Fetch site-level aggregate data"""
        
        # Query: Get counts, not individual records
        query = """
        SELECT 
            COUNT(*) as total_enrolled,
            COUNT(CASE WHEN status='dropout' THEN 1 END) / 
                COUNT(*) as dropout_rate,
            AVG(age) as avg_age,
            COUNT(CASE WHEN gender='F' THEN 1 END) / 
                COUNT(*) as pct_female
        FROM trial_enrollments
        WHERE trial_id = ? AND site_id = ?
        """
        
        result = await self.db.query(query, trial_id, site_id)
        
        # CRITICAL: Never return individual names, ages, or PHI
        return AggregatePatientData(
            site_id=site_id,
            enrollment_rate_per_week=result.total_enrolled / weeks_elapsed,
            dropout_rate=result.dropout_rate,
            demographic_summary={
                "avg_age": result.avg_age,
                "pct_female": result.pct_female,
            }
        )

# HIPAA compliance
class HIIPACompliant:
    """Ensures no patient data leaks"""
    
    async def log_agent_decision(self, decision: dict):
        """Log agent action without logging patient data"""
        
        # Allowed:
        audit_entry = {
            "timestamp": now(),
            "agent_action": decision["action"],
            "site_id": decision["site_id"],
            "reasoning": "Dropout rate too high",
        }
        
        # NOT allowed:
        # "Patient John Doe dropped out because..."
        # "3 patients from site 15 with condition X..."
        # Any individually identifiable information
        
        await self.audit_log.record(audit_entry)
```

**Why This Works:**

- Agent never touches individual patient data. Only aggregates.
- HIPAA compliance is automatic. No PHI, no violation.
- Privacy is a feature, not a constraint.

**What to Learn:** In healthcare, agents can be powerful without being creepy. Use aggregates and differential privacy to let agents learn from data without access to individuals.

---

### 4. Alan — Healthcare Customer Service with Compliance

**The Problem:** Customers call with health questions. Some are simple ("Where's my claim?"). Some are complex ("Can I take this drug with that drug?"). Agents could handle tier 1, route tier 2 to humans.

**Architecture Decision:**

```python
# Alan's "tier-based routing" pattern

from enum import Enum

class CallTier(Enum):
    SIMPLE = 1     # Agent handles: "Where is my claim?"
    COMPLEX = 2    # Agent suggests, human approves: "Drug interaction?"
    CRITICAL = 3   # Human only: emergency/safety

class AlanHealthcareAgent:
    """Customer service agent that knows its limits"""
    
    async def handle_call(self, customer_id: str, question: str) -> dict:
        """Route based on complexity"""
        
        # Step 1: Classify the question
        tier = await self.classify_question(question)
        
        # Step 2: Handle based on tier
        if tier == CallTier.SIMPLE:
            return await self.handle_simple(customer_id, question)
        elif tier == CallTier.COMPLEX:
            return await self.handle_complex(customer_id, question)
        elif tier == CallTier.CRITICAL:
            return await self.escalate_to_human(customer_id, question)
    
    async def classify_question(self, question: str) -> CallTier:
        """What tier of response is needed?"""
        
        # Simple questions: Claims, coverage, eligibility
        simple_keywords = [
            "claim status",
            "coverage",
            "deductible",
            "premium",
            "benefits",
        ]
        
        if any(kw in question.lower() for kw in simple_keywords):
            return CallTier.SIMPLE
        
        # Complex questions: Drug interactions, side effects
        complex_keywords = [
            "can i take",
            "side effects",
            "interaction",
            "medication",
            "allergy",
        ]
        
        if any(kw in question.lower() for kw in complex_keywords):
            return CallTier.COMPLEX
        
        # Critical: Emergency, urgent, high-risk
        if any(kw in question.lower() for kw in ["emergency", "ER", "hospital", "severe"]):
            return CallTier.CRITICAL
        
        return CallTier.COMPLEX  # Default: assume complex
    
    async def handle_simple(self, customer_id: str, question: str) -> dict:
        """Claims + coverage questions: agent is confident"""
        
        # Look up customer policy
        policy = await self.db.get_policy(customer_id)
        
        # Answer directly
        if "claim status" in question.lower():
            claims = await self.db.get_claims(customer_id)
            pending = [c for c in claims if c.status == "pending"]
            
            response = f"You have {len(pending)} pending claims. "
            if pending:
                response += f"Oldest is from {pending[0].date}."
            
            return {
                "response": response,
                "agent_handled": True,
                "confidence": 0.95,
                "requires_human": False,
            }
        
        return {
            "response": "I didn't understand that. Let me connect you with a specialist.",
            "agent_handled": False,
            "requires_human": True,
        }
    
    async def handle_complex(self, customer_id: str, question: str) -> dict:
        """Drug interactions: agent researches, human approves"""
        
        # Extract drugs from question
        # "Can I take Lisinopril with Metformin?"
        
        drugs = await self.extract_drugs(question)
        
        if not drugs:
            return {
                "response": "I didn't catch which medications. Can you list them?",
                "requires_human": True,
            }
        
        # Research interaction
        interaction = await self.check_drug_interaction(drugs[0], drugs[1])
        
        # Agent's research (with sources)
        research = {
            "drugs": drugs,
            "known_interaction": interaction.severity != "none",
            "severity": interaction.severity,  # "none", "mild", "moderate", "severe"
            "source": interaction.source,  # "FDA", "NIH", "UpToDate"
            "agent_confidence": 0.9,
        }
        
        # Agent suggests response, human approves
        if interaction.severity == "severe":
            # Agent cannot recommend anything; escalate
            return {
                "response": f"There's a potential SEVERE interaction between {drugs[0]} and {drugs[1]}. A pharmacist will review this and call you within 1 hour.",
                "research": research,
                "requires_human": True,
                "escalation_level": "urgent",
            }
        else:
            # Agent can suggest, but flag for human review
            return {
                "response": f"Research shows {interaction.severity} interaction between {drugs[0]} and {drugs[1]}. {interaction.recommendation}",
                "research": research,
                "requires_human": True,  # Always, for drug interactions
                "escalation_level": "normal",
            }
    
    async def extract_drugs(self, question: str) -> list[str]:
        """Parse question to find drug names"""
        
        # Simple approach: match against known drugs
        known_drugs = await self.load_drug_database()
        
        drugs_found = []
        for drug in known_drugs:
            if drug.lower() in question.lower():
                drugs_found.append(drug)
        
        return drugs_found

# Human review workflow
class PharmacistReview:
    """Pharmacist approves complex recommendations"""
    
    async def review_interaction(self, research: dict):
        """Pharmacist makes final call"""
        
        # UI shows:
        # ┌──────────────────────────────────┐
        # │ Lisinopril + Metformin           │
        # │                                  │
        # │ Agent research:                  │
        # │ - Known interaction: YES         │
        # │ - Severity: MODERATE             │
        # │ - Source: FDA + UpToDate         │
        # │                                  │
        # │ Recommendation:                  │
        # │ "Both are commonly taken         │
        # │  together. Monitor blood         │
        # │  pressure and kidney function"   │
        # │                                  │
        # │ [Approve] [Edit] [Escalate]     │
        # └──────────────────────────────────┘
        
        # Pharmacist: approve (1-click) or edit
        decision = await self.get_decision()
        
        # Send to customer
        if decision == "approve":
            await self.send_response_to_customer()
        else:
            await self.edit_and_send()
```

**Why This Works:**

- Simple questions: agent answers (fast).
- Complex questions: agent researches, human approves (safe).
- Critical questions: human only (patient safety first).

**What to Learn:** Tiered routing lets agents be both fast and safe. The agent knows its limits and escalates when needed.

---

## Key Design Question

**How do you design an agent that helps a doctor but can never replace a doctor's judgment?**

My answer:

```python
class AugmentingAgent:
    """Agent designed to augment, not replace"""
    
    async def support_diagnosis(
        self,
        patient: dict,
        doctor_impression: str,
    ) -> dict:
        """Agent gathers evidence; doctor decides"""
        
        # Phase 1: Doctor makes initial impression
        # (doctor has examined patient, ordered tests)
        
        # Phase 2: Agent gathers supporting evidence
        evidence = await self.gather_evidence(patient)
        
        # Phase 3: Agent presents evidence with confidence
        presentation = await self.present_evidence(
            evidence,
            doctor_impression,
        )
        
        # Phase 4: Doctor uses or ignores agent's evidence
        # (agent has no power to override doctor)
        
        return presentation
    
    async def gather_evidence(self, patient: dict) -> dict:
        """Agent researches, doesn't diagnose"""
        
        symptoms = patient["chief_complaint"]
        
        # Example: Patient presents with chest pain
        
        differential = {
            "ACS (acute coronary syndrome)": {
                "likelihood_given_presentation": 0.35,
                "evidence_for": [
                    "Substernal chest pain radiating to left arm",
                    "Associated with exertion",
                ],
                "evidence_against": [
                    "Normal troponin (though serial troponin needed)",
                ],
                "next_steps": [
                    "Serial troponin (3 hours)",
                    "EKG with ST changes",
                    "Cardiology consultation if elevated",
                ],
                "sources": [
                    "ACC/AHA Guidelines 2023",
                    "NEJM: Chest Pain Evaluation",
                ],
            },
            "Pulmonary Embolism": {
                "likelihood_given_presentation": 0.15,
                "evidence_for": [
                    "Acute chest pain",
                    "Shortness of breath",
                ],
                "evidence_against": [
                    "No leg swelling or pain",
                    "Normal oxygen saturation",
                ],
                "next_steps": [
                    "D-dimer if clinical suspicion",
                    "CTA chest if D-dimer elevated",
                ],
                "sources": [
                    "ACEP PE Guidelines",
                ],
            },
            "Musculoskeletal": {
                "likelihood_given_presentation": 0.30,
                "evidence_for": [
                    "Sharp pain with palpation",
                    "Reproducible with movement",
                ],
                "evidence_against": [
                    "Associated with exertion",
                ],
                "next_steps": [
                    "Reassurance",
                    "NSAIDs",
                    "Follow-up if symptoms persist",
                ],
                "sources": [
                    "Primary care guidelines",
                ],
            },
        }
        
        return differential
    
    async def present_evidence(
        self,
        evidence: dict,
        doctor_impression: str,
    ) -> dict:
        """Present findings to doctor"""
        
        # CRITICAL: Order by how well they match doctor's impression
        # Don't contradict; augment
        
        # If doctor thinks "ACS", put ACS first
        # But show all differentials
        
        ranked = self._rank_by_alignment(evidence, doctor_impression)
        
        presentation = {
            "doctor_impression": doctor_impression,
            "agent_analysis": "For reference, here are differential diagnoses based on the presentation",
            "differentials": ranked,
            "disclaimer": "This is clinical decision support, not a diagnosis. The physician's clinical judgment is final.",
            "next_actions_summary": self._synthesize_next_steps(ranked),
        }
        
        return presentation
    
    def _rank_by_alignment(self, evidence: dict, doctor_impression: str) -> list:
        """Rank differentials by match to doctor's impression"""
        
        # If doctor thinks ACS, put ACS first (it aligns with their thinking)
        # Then list others for completeness
        
        ranked = sorted(
            evidence.items(),
            key=lambda x: (
                # First: does it match doctor's impression?
                1 if doctor_impression.lower() in x[0].lower() else 0,
                # Second: likelihood
                -x[1]["likelihood_given_presentation"],
            ),
            reverse=True,
        )
        
        return [{"condition": k, **v} for k, v in ranked]
    
    def _synthesize_next_steps(self, differentials: list) -> list:
        """What should doctor do next?"""
        
        all_steps = []
        for diff in differentials:
            all_steps.extend(diff.get("next_steps", []))
        
        # Remove duplicates, preserve order
        seen = set()
        unique_steps = []
        for step in all_steps:
            if step not in seen:
                unique_steps.append(step)
                seen.add(step)
        
        return unique_steps

# Key principle: The agent's output should REDUCE the doctor's cognitive load
# Not by deciding for them, but by organizing information

# Example: Without agent, doctor thinks:
# "Chest pain... could be ACS, PE, MSK, anxiety, GERD, pleurisy...
#  Let me think through each one..."

# With agent, doctor sees:
# "Here's evidence for each. Here's what to do next for each.
#  Which one do you think it is?"

# Agent saves time without removing judgment
```

---

## Cross-Domain Lessons

1. **Explainability is the feature, not an afterthought.**
   - Doctor needs to see sources for every recommendation.
   - "Because the model said so" is not acceptable.
   - Confidence scores matter.

2. **Agents augment doctors; they never replace doctors.**
   - Even the best diagnostic AI should serve as decision support.
   - Doctor can always override. Agent can never override doctor.
   - The bond of trust between doctor and patient is sacred.

3. **Patient privacy is non-negotiable.**
   - Use aggregates, not individuals.
   - Use differential privacy.
   - If you access patient data, you have regulatory liability.

4. **Clinical validation is required.**
   - Agent's performance must be proven in prospective trials, not just retrospective.
   - FDA classification determines what's required.
   - Internal evals are not enough.

5. **Continuous monitoring saves lives.**
   - Adverse events must trigger alerts, not just logs.
   - Escalation paths must be clear and fast.
   - Safety > speed.

