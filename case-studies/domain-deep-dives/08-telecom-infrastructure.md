# Telecom & Infrastructure: Domain Deep Dive

Imagine an agent tells your network: "I'm going to route 30% of traffic through a different path to reduce latency." 

Three things happen instantly:
1. The route changes
2. 50 million people lose service for 0.3 seconds
3. Your company loses $5M in SLA penalties

This is why telecom and infrastructure are different: **Decisions have immediate physical consequences that you can't undo.**

Most domains have a safety margin. "The recommendation engine got this wrong" = customer sees a bad product rec. "The network routing agent got this wrong" = millions of people lose service.

## Domain Constraints That Kill Naive Approaches

### 1. **Network Complexity Is Combinatorial**
A typical telecom network has:
- 10,000+ routers
- 100,000+ links (cables, radio cells)
- 1000+ peering relationships (other carriers)
- Real-time traffic patterns that change minute-by-minute

An agent can't "understand" this network the way a human engineer can. It can understand *parts* of it.

### 2. **Legacy Systems Don't Support Real Agents**
Telecom infrastructure often includes:
- Equipment from 2005 (still working, no replacement budget)
- Proprietary APIs (no documentation)
- Firmware that crashes if you send it the wrong command format
- Manual configuration files that are the source of truth (not APIs)

You can't train a modern agent on a 20-year-old network.

### 3. **Zero-Downtime Constraint**
Airlines can't have their booking system down for 1 hour to upgrade.
Telecom can't have any downtime while pushing a change.

This requires:
- Dual systems (run two configs in parallel, switch between them)
- Staged rollouts (change 0.1% first, then 1%, then 100%)
- Instant rollback (if something breaks, revert in <1 second)

Agents need to support this architecture.

### 4. **Safety-Critical Decisions Require Symbolic Reasoning**
Network change: "Remove link between Router A and Router B"

Before applying it:
- Is Router B still reachable via another path?
- If we remove this link, does traffic get rerouted safely?
- Are there any loops created?
- Will latency increase for any critical services?

These are logical questions, not pattern matching. You need *symbolic reasoning* + LLM reasoning, not just neural nets.

### 5. **Auditability Is Non-Negotiable**
A competitor's network goes down and files a lawsuit: "That carrier caused our outage."
You need to prove what your agent did, why it did it, and why it was safe.

Opaque ML models lose lawsuits. Symbolic systems win them.

---

## Architecture Focus: Symbolic + LLM Hybrid

Telecom's problem is unique: You need both LLM reasoning (natural language, context) *and* symbolic reasoning (formal logic, guaranteed correctness).

The solution: **Hybrid architecture where symbolic systems make final calls and LLMs prepare the analysis.**

```
Network Change Request (natural language):
"I want to reduce latency between NYC and Boston"
        │
        ├─→ [LLM PARSING] Parse request to intent
        │   A: Reduce latency (NYC-Boston link)
        │
        ├─→ [SYMBOLIC ANALYSIS] Graph reasoning
        │   Q: What are the current paths NYC ↔ Boston?
        │   Q: What links are in use? What's backup?
        │   Q: What's the current latency? Why?
        │
        ├─→ [LLM REASONING] Generate options
        │   Option 1: Use fiber route instead of microwave
        │   Option 2: Reroute via Atlanta (adds distance)
        │   Option 3: Increase capacity on current route
        │
        ├─→ [SYMBOLIC VALIDATION] Check safety
        │   For each option:
        │   - Is path still redundant if we apply change?
        │   - Will any link exceed capacity?
        │   - Are there any routing loops?
        │   A: [Option 1 is safe. Option 2 is risky. Option 3 is safe.]
        │
        ├─→ [LLM RECOMMENDATION] Rank options
        │   "Option 1 is fastest to implement.
        │    Option 3 is lowest risk.
        │    Recommendation: Option 1 with staged rollout."
        │
        └─→ [HUMAN DECISION] Engineer approves
            → [SYMBOLIC EXECUTION] Apply change safely
            → [MONITORING] Verify change took effect
```

### **Symbolic Graph: Network as Data**

```python
class NetworkTopology(Agent):
    """
    The network isn't learned. It's modeled.
    Graph database: Routers are nodes. Links are edges.
    
    Every change is validated against the graph before execution.
    """
    
    def __init__(self):
        self.graph = NetworkGraph()
        # Nodes: routers, servers, peering points
        # Edges: physical links (fiber, wireless, leased lines)
        # Edge attributes: capacity, latency, utilization, vendor
        
        self.constraints = NetworkConstraints()
        # Rule 1: Every critical node must have 2+ disjoint paths
        # Rule 2: No link can exceed 80% utilization
        # Rule 3: Latency for real-time traffic < 50ms
        # Rule 4: Rerouting must complete in < 5 seconds
    
    def validate_change(self, change: NetworkChange) -> ValidationResult:
        """
        Before applying change, prove it's safe.
        
        Example change: "Remove link between Router A and Router B"
        """
        
        # Simulate the change in a copy of the graph
        graph_after = self.graph.copy()
        graph_after.remove_edge(change.from_router, change.to_router)
        
        # Check constraint: Is every critical node still reachable?
        validation_failures = []
        
        for critical_node in self.graph.critical_nodes:
            # In original graph, find all paths to this node
            paths_before = list(nx.all_simple_paths(
                self.graph, "backbone", critical_node
            ))
            
            # In modified graph, find all paths to this node
            paths_after = list(nx.all_simple_paths(
                graph_after, "backbone", critical_node
            ))
            
            if len(paths_before) >= 2 and len(paths_after) < 2:
                # We removed redundancy
                validation_failures.append(
                    ValidationFailure(
                        constraint="Critical node must be 2+ hops from backbone",
                        node=critical_node,
                        reason="Change removed redundancy"
                    )
                )
        
        # Check constraint: Is any link overutilized?
        for edge in graph_after.edges():
            current_utilization = graph_after[edge[0]][edge[1]]["utilization"]
            
            # Simulate removing the failed link - where does traffic reroute?
            graph_failed = graph_after.copy()
            graph_failed.remove_edge(edge[0], edge[1])
            
            try:
                alternate_path = nx.shortest_path(graph_failed, edge[0], edge[1])
                new_load = self.estimate_load_on_path(alternate_path)
                
                if new_load > 80:
                    validation_failures.append(
                        ValidationFailure(
                            constraint="No link exceeds 80% utilization after failure",
                            link=edge,
                            reason=f"Alternate path would be {new_load:.0%} utilized"
                        )
                    )
            except nx.NetworkXNoPath:
                # No alternate path exists
                validation_failures.append(
                    ValidationFailure(
                        constraint="All critical paths must be redundant",
                        link=edge,
                        reason="No alternate path exists if link fails"
                    )
                )
        
        if validation_failures:
            return ValidationResult(
                status="UNSAFE",
                failures=validation_failures,
                recommendation="Don't apply this change without engineering review"
            )
        else:
            return ValidationResult(
                status="SAFE",
                confidence=0.99,
                recommendation="Safe to apply"
            )
```

**Key insight**: The LLM generates the change request. Symbolic reasoning validates it. No ML involved in safety-critical logic.

### **LLM + Symbolic: Change Recommendation**

```python
class NetworkChangeAgent(Agent):
    """
    Hybrid: LLM for reasoning about intent, symbolic for validation.
    """
    
    def recommend_change(self, objective: str) -> ChangeRecommendation:
        """
        Objective: "Reduce latency for NYC-Boston traffic by 20%"
        """
        
        # Step 1: Parse using LLM
        parsed_intent = self.llm.parse(
            f"""
            Network objective: {objective}
            
            Parse this into structured form:
            - What links/paths should we analyze?
            - What's the goal metric?
            - What's the constraint (can't lose redundancy)?
            
            Current network state (from graph database):
            {self.graph.describe_paths("NYC", "Boston")}
            
            Return JSON: {{"links": [...], "goal": "...", "constraint": "..."}}
            """
        )
        
        # Step 2: Generate options using LLM
        options = self.llm.generate(
            f"""
            Network state: {self.graph.describe()}
            Objective: {objective}
            
            Generate 3 options to achieve this objective:
            1. [Option 1: what change to make]
            2. [Option 2: what change to make]
            3. [Option 3: what change to make]
            
            For each, estimate:
            - How much latency improvement?
            - How long to implement?
            - Any risks?
            
            Return JSON list.
            """
        )
        
        # Step 3: Validate each option using symbolic reasoning
        validated_options = []
        
        for option in options:
            change = NetworkChange(
                from_router=option.from_router,
                to_router=option.to_router,
                change_type=option.change_type
            )
            
            validation = self.topology.validate_change(change)
            
            validated_options.append({
                "option": option,
                "is_safe": validation.status == "SAFE",
                "validation_failures": validation.failures if not validation.is_safe else None
            })
        
        # Step 4: Rank using LLM
        ranking = self.llm.rank(
            f"""
            Options for: {objective}
            
            Option 1: {validated_options[0]}
            Option 2: {validated_options[1]}
            Option 3: {validated_options[2]}
            
            Rank by:
            1. Safety (symbolic validation passed?)
            2. Latency improvement (estimated)
            3. Time to implement
            4. Risk level
            
            Recommend the best option with reasoning.
            """
        )
        
        return ChangeRecommendation(
            objective=objective,
            recommended_change=ranking.top_option,
            reasoning=ranking.reasoning,
            safety_status="SAFE" if ranking.top_option.is_safe else "UNSAFE",
            requires_human_approval=True  # Always
        )
```

**Key decision**: LLM generates, symbolic validates, human approves, symbolic executes.

---

## Case Studies: Where It Broke (And How They Fixed It)

### **Case Study 1: British Telecom's Autonomous Network Operations**

**The Problem**
BT manages a network spanning the UK. Every day, 1000+ changes:
- Link failures (fiber cuts)
- Capacity issues (congestion)
- Equipment upgrades
- Peering changes

Each change traditionally required:
- 2-3 engineers to analyze
- Approval from NOC (Network Operations Center)
- 30+ minutes to implement
- Another 30 minutes for monitoring

Total: ~1 hour per change. With 1000+ changes/day, that's impossible.

**The Solution: Staged Autonomy**

BT built agents that could handle *low-risk* changes automatically:
- Rebalance load across links (don't change topology)
- Adjust traffic engineering parameters
- Update traffic policies (no hardware changes)

For *high-risk* changes (topology, peering), the system:
- Generates the recommendation
- Runs safety checks
- Asks the NOC engineer: "OK to apply?"

```python
class BT_NetworkAgent(Agent):
    """
    Three levels of autonomy:
    1. Fully autonomous (rebalancing, tuning)
    2. Recommended (human approves)
    3. Analyzed only (human decides)
    """
    
    def process_change_request(
        self,
        request: ChangeRequest
    ) -> ChangeDecision:
        
        risk_score = self.assess_risk(request)
        
        if risk_score < 0.2:  # Low risk
            # Fully autonomous
            decision = self.apply_automatically(request)
            self.notify_engineer("Change applied automatically")
            return decision
        
        elif risk_score < 0.6:  # Medium risk
            # Recommended, need approval
            recommendation = self.recommend_change(request)
            self.ask_engineer_approval(recommendation)
            # Waits for human response
            return decision
        
        else:  # High risk
            # Analyze only
            analysis = self.analyze_change(request)
            self.send_analysis_to_engineer(analysis)
            return ChangeDecision(
                status="REQUIRES_ANALYSIS",
                analysis=analysis
            )
    
    def assess_risk(self, request: ChangeRequest) -> float:
        """
        Symbolic reasoning: Does this change violate constraints?
        """
        
        risk_factors = []
        
        # Is this a topology change?
        if request.changes_topology:
            risk_factors.append(("topology_change", 0.3))
        
        # Does it remove redundancy?
        if not self.topology.validate_change(request).is_safe:
            risk_factors.append(("removes_redundancy", 0.5))
        
        # Does it affect peering?
        if request.affects_peering:
            risk_factors.append(("peering_change", 0.4))
        
        # Time of day (off-peak is lower risk)
        if self.is_peak_hours():
            risk_factors.append(("peak_hours", 0.2))
        
        # Aggregate risk
        risk_score = sum(score for _, score in risk_factors)
        risk_score = min(1.0, risk_score)  # Cap at 1.0
        
        return risk_score
```

**Real Numbers**
- 95% of changes are low-risk (fully autonomous)
- 4% are medium-risk (recommended)
- 1% are high-risk (analysis only)
- Mean time to change: 2 minutes (vs. 60 before)
- Zero unplanned outages caused by agent changes
- SLA penalty reduction: 60%

**Key Design Decision: Why Not 100% Autonomous?**
That last 1% of high-risk changes causes 80% of potential outages. Automating them would save 0.1% of time but risk losing 10x more revenue in SLA penalties.

They kept humans in the loop for the risky stuff.

---

### **Case Study 2: Ericsson's Symbolic Reasoning + LLM Hybrid**

**The Problem**
Ericsson builds telecom network equipment. Their systems need to:
- Detect anomalies in network behavior
- Recommend fixes to equipment configuration
- Explain the fixes in terms humans understand

Traditional approach: Neural network anomaly detection.
Problem: Customers want explanations. "The neural net said your config is wrong" isn't an explanation.

**The Solution: Symbolic Representation + LLM**

```
Network Telemetry
├─ Link latency
├─ Packet loss
├─ CPU utilization
├─ Buffer usage
└─ Error rates

        │
        ▼

[Symbolic Rule Engine]
If (latency > 100ms) AND (packet_loss > 0.1%) THEN
  → Probable cause: Buffer overflow
  → Diagnosis: "Link approaching capacity"
  → Recommendation: "Increase buffer size or reduce traffic"

        │
        ▼

[LLM Explanation Generator]
"Your network is experiencing high latency with packet loss.
 This is likely because the buffer on link X is full.
 I recommend increasing the buffer from 10MB to 20MB.
 This will cost no money and take 2 minutes to apply."

        │
        ▼

[Symbolic Safety Check]
Can we apply this without breaking anything?
- Is buffer size adjustable? YES
- Does it affect other configs? NO
- Will it solve the problem? YES (with 85% confidence)

        │
        ▼

[Human Review + Execute]
Engineer reviews explanation, approves, applies change.
```

**Code Example**
```python
class SymbolicRuleEngine(Agent):
    """
    Hard-coded rules from Ericsson domain experts.
    If rule fires, explanation is deterministic.
    """
    
    def diagnose_issue(self, telemetry: NetworkTelemetry) -> Diagnosis:
        
        issues = []
        
        # Rule 1: High latency + packet loss → buffer problem
        if (telemetry.latency_ms > 100 and 
            telemetry.packet_loss_pct > 0.1):
            
            issues.append(Diagnosis(
                symptom="High latency with packet loss",
                probable_cause="Buffer overflow or congestion",
                confidence=0.85,
                affected_link=telemetry.congested_link
            ))
        
        # Rule 2: High CPU + thermal throttling → thermal issue
        if (telemetry.cpu_utilization > 90 and
            telemetry.current_temp_c > 80):
            
            issues.append(Diagnosis(
                symptom="High CPU with thermal throttling",
                probable_cause="Insufficient cooling or overload",
                confidence=0.90,
                affected_equipment=telemetry.hot_equipment
            ))
        
        # Rule 3: Asymmetric latency → routing issue
        if (abs(telemetry.latency_forward_ms - telemetry.latency_backward_ms) > 20):
            
            issues.append(Diagnosis(
                symptom="Asymmetric latency (forward vs backward)",
                probable_cause="Asymmetric routing through different paths",
                confidence=0.75,
                affected_link="Unknown (check routing tables)"
            ))
        
        return Diagnosis(
            issues=issues,
            confidence=self.aggregate_confidence(issues)
        )

class LLMExplainer(Agent):
    """
    Given a diagnosis, generate human-readable explanation.
    """
    
    def explain_and_recommend(
        self,
        diagnosis: Diagnosis
    ) -> Explanation:
        
        prompt = f"""
        Network diagnosis:
        Symptoms: {diagnosis.symptom}
        Probable cause: {diagnosis.probable_cause}
        Confidence: {diagnosis.confidence:.0%}
        
        Generate a brief explanation of what's happening and what to do.
        Use non-technical language.
        Include estimated time to fix and impact.
        
        Example format:
        "Your link is congested (traffic is too high).
         I recommend increasing the buffer from 10MB to 20MB.
         This takes 2 minutes and has no cost."
        """
        
        explanation = self.llm.generate(prompt)
        
        return Explanation(
            diagnosis=diagnosis,
            explanation_text=explanation,
            estimated_time_to_fix="2 minutes",
            estimated_cost="$0",
            confidence=diagnosis.confidence
        )

class SymbolicExecutor(Agent):
    """
    Check if recommendation is safe, then execute.
    """
    
    def apply_recommendation(
        self,
        recommendation: Recommendation
    ) -> ExecutionResult:
        
        # Symbolic check: Does this violate any constraints?
        checks = self.run_safety_checks(recommendation)
        
        if not all(check.passed for check in checks):
            return ExecutionResult(
                status="UNSAFE",
                failures=[c for c in checks if not c.passed]
            )
        
        # Apply the change
        result = self.apply_config_change(recommendation)
        
        # Monitor for issues
        post_change_telemetry = self.monitor_for(5 * 60)  # 5 minutes
        
        if post_change_telemetry.latency_ms < diagnosis.latency_ms:
            return ExecutionResult(
                status="SUCCESS",
                improvement=diagnosis.latency_ms - post_change_telemetry.latency_ms
            )
        else:
            # Rollback immediately
            self.rollback_config_change()
            return ExecutionResult(
                status="FAILED",
                reason="Change didn't improve issue, rolled back"
            )
```

**Real Numbers**
- Rule engine has 50+ rules (hand-coded by experts)
- Each rule takes ~5 minutes to code + test
- System resolves 60% of issues automatically
- For remaining 40%, provides explanations that engineers act on
- Customer satisfaction: 92% (they understand what's happening)
- Mean time to recovery: 8 minutes (vs. 45 before)

**Key Design**: Symbolic + LLM is faster and more explainable than pure neural networks.

---

### **Case Study 3: Totogi's Automated Change Request Processing**

**The Problem**
Totogi processes 1000s of network changes daily. Each change request is:
- In natural language (from engineers)
- Potentially ambiguous
- Potentially dangerous

Example:
"Increase bandwidth to customer XYZ's site"
- Which site? (They have 3)
- Increase from where? (Multiple entry points)
- How much? (Request doesn't specify)

**The Solution: Parse → Validate → Recommend → Execute**

```python
class ChangeRequestProcessor(Agent):
    
    def process_request(self, request_text: str) -> ChangeResult:
        """
        Example: "Increase bandwidth to customer XYZ"
        
        Step 1: Parse ambiguity
        Step 2: Ask clarifying questions if needed
        Step 3: Validate against network constraints
        Step 4: Recommend specific change
        Step 5: Execute with human approval
        """
        
        # Step 1: Parse using LLM
        parsed = self.llm.parse(
            f"""
            Network change request: "{request_text}"
            
            Extract:
            - Customer ID
            - Sites affected
            - Current bandwidth
            - Requested bandwidth (if specified)
            - Urgency level
            - Any constraints mentioned
            """
        )
        
        # Step 2: Check ambiguity
        ambiguities = self.check_ambiguity(parsed)
        
        if ambiguities:
            # Ask clarifying questions
            clarification = self.ask_for_clarification(ambiguities)
            parsed = self.merge_clarification(parsed, clarification)
        
        # Step 3: Validate against network
        validation = self.symbolic_validator.validate(parsed)
        
        if not validation.is_feasible:
            return ChangeResult(
                status="INFEASIBLE",
                reason=validation.failure_reason,
                suggestion=validation.suggested_alternative
            )
        
        # Step 4: Recommend specific change
        recommendation = self.recommend_change(parsed, validation)
        
        # Step 5: Execute with approval
        approval = self.request_approval(recommendation)
        
        if approval.approved:
            result = self.execute_change(recommendation)
            return ChangeResult(
                status="COMPLETED",
                change_id=result.change_id,
                impact=result.impact
            )
        else:
            return ChangeResult(
                status="REJECTED",
                reason=approval.reason
            )
```

**Real Numbers**
- 1000+ change requests/week processed
- 80% require no clarification (parsed correctly first try)
- 20% have ambiguities (ask 1-2 clarifying questions)
- 0 failures due to mis-parsing (safety validation catches them)
- Processing latency: 2 minutes (vs. 30 minutes manual)

---

### **Case Study 4: The Network Agent That Caused a Cascade Failure**

**The Problem**
A telecom company deployed an agent to rebalance traffic across links.
The agent was trained to:
- Monitor link utilization
- Move traffic to less-congested paths
- Optimize for latency

It worked great... until it didn't.

**What Happened**
The agent detected congestion on Link A.
It moved traffic to Link B.
This caused congestion on Link B.
So it moved traffic to Link C.
Then Link D.
Then back to Link A.

The traffic kept bouncing between links, creating what's called "oscillation."

Meanwhile, every routing change takes ~100ms for the network to converge. With traffic bouncing every second, the network was constantly in transition, never stable.

Result: 15-minute outage affecting 2M users.

**The Root Cause**
The agent had no "delay" parameter. It reacted instantly to every congestion event.

Humans know: If Link A is 80% utilized, wait 30 seconds to see if it's temporary. Don't react to noise.

The agent didn't have this domain knowledge.

**The Fix**
```python
class SafeLoadBalancingAgent(Agent):
    """
    Key: Don't react instantly. Add hysteresis.
    """
    
    def __init__(self):
        self.congestion_threshold_move = 0.85  # Start moving at 85%
        self.congestion_threshold_stop = 0.70  # Stop moving at 70%
        
        self.min_observation_window = 60  # Wait 60s before deciding
        self.max_movement_frequency = 1  # Max 1 move per 5 minutes
    
    def rebalance_traffic(self, links: List[Link]) -> List[Change]:
        """
        Stable version with hysteresis.
        """
        
        changes = []
        
        for link in links:
            # Observation window: Is congestion persistent?
            history = link.utilization_history(last_60s)
            
            avg_utilization = mean(history)
            max_utilization = max(history)
            
            # Hysteresis: Only move if sustained high utilization
            if max_utilization > 0.85 and avg_utilization > 0.80:
                # Check: Have we moved traffic from this link recently?
                if self.time_since_last_move(link) > 5 * 60:  # Not in last 5 min
                    # Find alternative path
                    alternate_path = self.find_alternate_path(link)
                    
                    if alternate_path and not self.would_overload(alternate_path):
                        changes.append(Change(
                            from_link=link,
                            to_link=alternate_path,
                            reason="Sustained congestion"
                        ))
        
        return changes
```

**Key Lessons**
1. **Domain knowledge != ML knowledge**: Hysteresis is fundamental to network control, but not obvious to a neural network
2. **Add delays**: Wait for signals to persist before acting
3. **Add constraints**: "No more than 1 change per 5 minutes on the same link"
4. **Monitor oscillation**: Detect when the agent is thrashing and stop it

---

## The Key Design Question: How Do You Prevent Network Agents from Making Things Worse?

The answer has three parts:

### **1. Symbolic Validation (Constraints)**
Before applying any change:
```
✓ Is the network still connected after this change?
✓ Is redundancy maintained?
✓ Will any link exceed capacity?
✓ Will latency stay within SLA?
✓ Are there any routing loops?
```

If any check fails, don't apply the change.

### **2. Staged Rollout (Risk Management)**
Don't apply to 100% of traffic immediately:
```
Time 0:      Apply to 0.1% of traffic (canary)
Time 60s:    Monitor for issues
Time 120s:   If no issues, expand to 1%
Time 180s:   If no issues, expand to 10%
Time 300s:   If no issues, expand to 100%
```

If issues are detected, rollback immediately.

### **3. Bounded Autonomy (Human Approval)**
```
Low-risk changes (rebalancing):     Autonomous
Medium-risk changes (topology):     Human approves
High-risk changes (peering):        Human decides
```

No agent has unrestricted autonomy on network changes.

---

## Cross-Domain Lessons

### **1. Symbolic Systems > Neural Networks for Safety-Critical Logic**
Network topology is formal, provable, deterministic.
Use symbolic reasoning for constraints. Use LLM for reasoning about options.

### **2. Staged Rollout Is Mandatory**
Don't deploy changes to 100% of users/traffic at once.
Use canary deployments: 0.1% → 1% → 100%.

### **3. Rollback Must Be Instant**
If a change causes problems, revert in < 1 second.
Never let an agent decision cause cascading failures.

### **4. Hysteresis Prevents Oscillation**
Add delays. Don't react to every signal.
Wait for signals to persist before taking action.

### **5. Domain Experts Must Encode Rules**
Don't try to learn network constraints from data.
Have domain experts write rules. Rules are auditable, testable, explainable.

---

## Further Reading

- Bellman & Dreyfus on optimal routing algorithms
- Cisco's "Intent-Based Networking" white paper
- BGP (Border Gateway Protocol) spec: The foundation of internet routing
- Papers on network oscillation and control stability
- BT's "Autonomic Networking" research (2015-2018)

