# E-commerce / Retail: Agents at Billion-User Scale

## Domain Constraints

E-commerce is ruthless about economics. An agent that's 1% slower or 1% more expensive scales into millions of wasted dollars per day.

**The immutable constraints:**

- **Latency is revenue.** Every 100ms slower = measurable conversion loss. Agents must respond in <100ms for consumer-facing features, often <10ms for backend.
- **Scale is existential.** DoorDash runs over 10M products. Amazon sees 2B transactions daily. Your agent must work at that scale or it doesn't matter.
- **Personalization without privacy invasion.** Show the right product to the right person, but don't feel creepy. GDPR compliance at scale.
- **Wrong recommendations cost money.** Showing a $500 item to someone shopping for $20 groceries wastes their time and your ad budget. Precision matters.

---

## Architecture Focus

The pattern across e-commerce companies isn't "smarter recommenders". It's **multi-tier agents with latency budgets**.

```
Request arrives
│
├─ Tier 1 (cache, <5ms)
│  ├─ Recent searches?
│  ├─ Seasonal products?
│  └─ Global top sellers?
│
├─ Tier 2 (personalization, <50ms)
│  ├─ User embeddings (precomputed)
│  ├─ Quick product filtering
│  └─ Reranking with lightweight model
│
├─ Tier 3 (deep reasoning, <500ms)
│  ├─ Multi-turn orchestration
│  ├─ Heavy computation
│  └─ User feedback loops
│
└─ Response
   (if Tier 1 & 2 fail, return default)
```

**Key insight:** Multi-tier is not a fallback; it's the primary architecture. Tier 1 satisfies 95% of cases. Tiers 2-3 handle the complex 5%.

---

## Case Studies: Architecture + Design Decisions

### 1. DoorDash — Personalization Over 10M+ Products

**The Problem:** DoorDash's catalog is massive: 10M+ restaurants, each with 50-500 menu items. Recommending the "right" item per user per context (time of day, location, mood, budget) requires understanding billions of combinations.

**Architecture Decision:**

```python
# DoorDash's multi-tier recommendation pattern

from dataclasses import dataclass
from enum import Enum

class RecommendationTier(Enum):
    CACHE = 0          # Pre-computed, <5ms
    PERSONALIZED = 1   # Real-time embeddings, <50ms
    REASONING = 2      # Full agent reasoning, <500ms

@dataclass
class RecommendationContext:
    user_id: str
    location: tuple  # (lat, lon)
    time_of_day: str  # "breakfast", "lunch", "dinner", "late_night"
    cuisine_preference: str
    price_range: str
    delivery_time_willing_to_wait: int  # minutes

class DoorDashRecommendationAgent:
    """Multi-tier recommendation: fast by default"""
    
    async def get_recommendations(
        self,
        context: RecommendationContext,
        timeout_ms: int = 100
    ) -> list[dict]:
        """Get recommendations within latency budget"""
        
        start_time = time.time_ns()
        
        # Tier 1: Cache (use all budget?)
        tier1_results = await self._tier1_cache(context)
        if tier1_results and time.time_ns() - start_time < 5_000_000:  # 5ms
            return tier1_results
        
        # Tier 2: Personalization (50ms budget)
        tier2_results = await self._tier2_personalized(
            context,
            timeout_ms=min(50, timeout_ms - elapsed_ms(start_time))
        )
        if tier2_results:
            return tier2_results
        
        # Tier 3: Reasoning (remaining budget)
        tier3_results = await self._tier3_reasoning(
            context,
            timeout_ms=timeout_ms - elapsed_ms(start_time)
        )
        if tier3_results:
            return tier3_results
        
        # Fallback
        return await self._fallback_recommendations(context)
    
    async def _tier1_cache(self, context: RecommendationContext) -> list[dict]:
        """Pre-computed recommendations: very fast"""
        
        # Cache keys: by (location, time_of_day, price_range)
        cache_key = f"{context.location}|{context.time_of_day}|{context.price_range}"
        
        # Redis lookup
        cached = await self.redis.get(cache_key)
        
        if cached:
            # Return, but shuffle order per user (personalization)
            results = json.loads(cached)
            
            # Light personalization: reorder by user's preference
            user_pref = await self._get_user_cuisine_preference(context.user_id)
            results = self._reorder_by_preference(results, user_pref)
            
            return results
        
        return None
    
    async def _tier2_personalized(
        self,
        context: RecommendationContext,
        timeout_ms: int
    ) -> list[dict]:
        """Real-time personalization with embeddings"""
        
        # Step 1: Get user embedding (precomputed)
        user_emb = await self._get_user_embedding(context.user_id)
        
        # Step 2: Get candidates (fast ANN search)
        # "Find restaurants similar to user's embedding"
        candidate_restaurants = await self._ann_search(
            user_emb,
            limit=50,
            timeout_ms=20,
        )
        
        # Step 3: Quick reranking (lightweight model)
        ranked = await self._rerank_fast(
            candidate_restaurants,
            context,
            timeout_ms=20,
        )
        
        # Step 4: Expand to items
        results = []
        for restaurant in ranked[:5]:
            items = await self._get_top_items_for_restaurant(
                restaurant.id,
                context.user_id,
            )
            results.extend(items)
        
        return results[:10]
    
    async def _tier3_reasoning(
        self,
        context: RecommendationContext,
        timeout_ms: int
    ) -> list[dict]:
        """Full agent reasoning (expensive, only if needed)"""
        
        # Expensive operations:
        # - Multi-turn reasoning
        # - Why does user like cuisines?
        # - What's the occasion?
        # - What's user's mood?
        
        # Only run if Tier 2 failed or user is premium
        if not context.user_id.startswith("premium"):
            return None  # Don't waste budget
        
        reasoning = {
            "what_is_user_craving": await self._infer_craving(context),
            "what_restaurants_match": await self._find_matching_restaurants(
                context,
                timeout_ms=timeout_ms
            ),
            "what_items_per_restaurant": await self._select_items(context),
        }
        
        results = []
        for restaurant in reasoning["what_restaurants_match"][:3]:
            items = reasoning["what_items_per_restaurant"].get(restaurant.id, [])
            results.extend(items)
        
        return results[:10]
    
    async def _ann_search(
        self,
        user_embedding: list[float],
        limit: int,
        timeout_ms: int
    ) -> list[dict]:
        """Approximate Nearest Neighbor search"""
        
        # FAISS or equivalent: find similar restaurants
        # This is fast because embeddings are pre-computed
        
        # Query: "Find 50 restaurants most similar to this user"
        candidates = await self.faiss.search(
            user_embedding,
            k=limit,
        )
        
        return candidates
    
    async def _rerank_fast(
        self,
        candidates: list[dict],
        context: RecommendationContext,
        timeout_ms: int
    ) -> list[dict]:
        """Lightweight reranking"""
        
        # Don't use a big model; use heuristics
        
        scored = []
        for candidate in candidates:
            score = 0
            
            # Signal 1: Distance from user
            distance = self._calc_distance(candidate.location, context.location)
            score += (1 - distance / 10000) * 0.3  # Closer = higher score
            
            # Signal 2: Estimated delivery time
            estimated_time = await self._estimate_delivery(candidate.id)
            if estimated_time <= context.delivery_time_willing_to_wait:
                score += 0.4
            
            # Signal 3: User has ordered from here before?
            if await self._user_has_ordered_from(context.user_id, candidate.id):
                score += 0.2
            
            # Signal 4: Cuisine match
            if candidate.cuisine == context.cuisine_preference:
                score += 0.1
            
            scored.append((candidate, score))
        
        # Return top-k by score
        ranked = sorted(scored, key=lambda x: -x[1])
        return [r[0] for r in ranked]

# Cache strategy
class CacheStrategy:
    """Pre-compute cache for Tier 1"""
    
    async def warm_cache(self):
        """Pre-compute popular recommendations"""
        
        # Identify popular contexts
        # Example: (NYC, lunch, under $20)
        
        popular_contexts = [
            ("40.7128,-74.0060", "lunch", "under_20"),  # NYC lunch budget
            ("40.7128,-74.0060", "dinner", "under_50"), # NYC dinner mid
            ("37.7749,-122.4194", "lunch", "under_15"), # SF lunch budget
            # ... 1000s more
        ]
        
        for location, time_of_day, price_range in popular_contexts:
            # Compute recommendations
            recommendations = await self._compute_for_context(
                location, time_of_day, price_range
            )
            
            # Cache for 1 hour
            await self.redis.set(
                f"{location}|{time_of_day}|{price_range}",
                json.dumps(recommendations),
                ex=3600
            )

# Economics
class DoorDashEconomics:
    def cost_per_recommendation(self):
        return {
            "tier_1": 0.00001,  # Cache hit: almost free
            "tier_2": 0.0001,   # ANN search + reranking: cheap
            "tier_3": 0.001,    # Full reasoning: expensive
        }
    
    def usage_distribution(self):
        # Realistic distribution
        return {
            "tier_1": 0.70,  # 70% cache hits
            "tier_2": 0.25,  # 25% real-time personalization
            "tier_3": 0.05,  # 5% deep reasoning
        }
    
    def average_cost(self):
        dist = self.usage_distribution()
        costs = self.cost_per_recommendation()
        
        return sum(
            dist[tier] * costs[tier]
            for tier in ["tier_1", "tier_2", "tier_3"]
        )

# 100M requests per day
# Average cost: $400/day (and growing slowly with scale)
# Per user cost (500M users): negligible
```

**Why This Works:**

- Tier 1 handles 70% of cases instantly (cache hit).
- Tier 2 handles 25% with real-time personalization.
- Tier 3 handles 5% with heavy reasoning.
- Average latency: <50ms. Cost: negligible.
- If any tier fails, next tier tries. If all fail, fallback works.

**What to Learn:** At scale, multi-tier isn't a luxury; it's a requirement. Design every system as a cascade. Each tier should be >2x faster than the previous.

---

### 2. Amazon — Global Compliance Screening at 2B Daily Transactions

**The Problem:** Amazon processes 2B transactions per day across 180+ countries. Each transaction must be screened for: sanctions violations, fraud, AML, export controls, child labor (in sourcing), counterfeits. Agents must run on every transaction, within latency budget.

**Architecture Decision:**

```python
# Amazon's "parallel screening" pattern

from dataclasses import dataclass
from typing import Optional

@dataclass
class ScreeningResult:
    status: str  # "approved", "review", "blocked"
    risk_score: float  # 0.0-1.0
    checks_passed: list[str]
    checks_failed: list[str]
    estimated_review_time_hours: Optional[int]

class AmazonScreeningAgent:
    """Parallel screening: do many checks at once"""
    
    async def screen_transaction(self, txn: dict, timeout_ms: int = 100) -> ScreeningResult:
        """Screen transaction before processing"""
        
        # Run all checks in parallel
        checks = await asyncio.gather(
            self._check_sanctions(txn),
            self._check_fraud(txn),
            self._check_aml(txn),
            self._check_export_controls(txn),
            self._check_counterfeits(txn),
            timeout=timeout_ms / 1000,
        )
        
        # Synthesize
        sanctions_result, fraud_result, aml_result, export_result, counterfeit_result = checks
        
        # Decision rules
        failed = [
            check for check, result in [
                ("sanctions", sanctions_result),
                ("fraud", fraud_result),
                ("aml", aml_result),
                ("export_controls", export_result),
                ("counterfeits", counterfeit_result),
            ]
            if result.failed
        ]
        
        if "sanctions" in failed or "export_controls" in failed:
            # Hard block: regulatory violation
            return ScreeningResult(
                status="blocked",
                risk_score=1.0,
                checks_passed=[c for c, _ in checks if not _.failed],
                checks_failed=failed,
                estimated_review_time_hours=None,  # Won't be reviewed
            )
        
        if "aml" in failed or "fraud" in failed:
            # Escalate for review
            return ScreeningResult(
                status="review",
                risk_score=0.7,
                checks_passed=[c for c, _ in checks if not _.failed],
                checks_failed=failed,
                estimated_review_time_hours=24,  # Manual review
            )
        
        # All pass
        return ScreeningResult(
            status="approved",
            risk_score=0.1,
            checks_passed=[c for c in ["sanctions", "fraud", "aml", "export_controls", "counterfeits"]],
            checks_failed=[],
            estimated_review_time_hours=None,
        )
    
    async def _check_sanctions(self, txn: dict) -> dict:
        """Is buyer/seller on sanctions list?"""
        
        buyer_name = txn["buyer_name"]
        seller_name = txn["seller_name"]
        
        # Check against:
        # - OFAC SDN (Office of Foreign Assets Control)
        # - EU sanctions list
        # - UN Security Council
        # - Country-specific lists
        
        buyer_sanctioned = await self.sanctions_db.lookup(buyer_name)
        seller_sanctioned = await self.sanctions_db.lookup(seller_name)
        
        failed = buyer_sanctioned or seller_sanctioned
        
        return {
            "check": "sanctions",
            "failed": failed,
            "reason": f"Buyer on list" if buyer_sanctioned else f"Seller on list" if seller_sanctioned else None,
        }
    
    async def _check_fraud(self, txn: dict) -> dict:
        """Is this transaction likely fraud?"""
        
        # ML model trained on historical fraud
        features = self._extract_fraud_features(txn)
        
        fraud_score = await self.fraud_model.predict(features)
        
        # Threshold
        failed = fraud_score > 0.8
        
        return {
            "check": "fraud",
            "failed": failed,
            "score": fraud_score,
        }
    
    async def _check_aml(self, txn: dict) -> dict:
        """Are there AML red flags?"""
        
        # Check 1: Large amount + new account?
        large_amount = txn["amount"] > 10000
        new_account = (now() - txn["account_age"]) < timedelta(days=7)
        
        if large_amount and new_account:
            return {
                "check": "aml",
                "failed": True,
                "reason": "Large amount from new account",
            }
        
        # Check 2: Rapid sequence of transactions?
        recent_txns = await self.db.count_recent_transactions(
            txn["seller_id"],
            time_window=timedelta(hours=1)
        )
        
        if recent_txns > 100:  # More than 100 txns in 1 hour
            return {
                "check": "aml",
                "failed": True,
                "reason": "Unusual transaction velocity",
            }
        
        return {
            "check": "aml",
            "failed": False,
        }
    
    async def _check_export_controls(self, txn: dict) -> dict:
        """Is seller exporting to restricted country?"""
        
        seller_country = txn["seller_country"]
        buyer_country = txn["buyer_country"]
        product_category = txn["product_category"]
        
        # EAR (Export Administration Regulations)
        # Some products can't be sold to certain countries
        
        restricted = await self.export_control_db.is_restricted(
            from_country=seller_country,
            to_country=buyer_country,
            product=product_category,
        )
        
        return {
            "check": "export_controls",
            "failed": restricted,
            "reason": f"Restricted export: {seller_country} -> {buyer_country}" if restricted else None,
        }
    
    async def _check_counterfeits(self, txn: dict) -> dict:
        """Is this likely a counterfeit product?"""
        
        # Check 1: Brand complains about seller?
        brand = txn["brand"]
        seller_id = txn["seller_id"]
        
        complaints = await self.db.count_complaints(
            brand=brand,
            seller_id=seller_id,
        )
        
        if complaints > 10:
            return {
                "check": "counterfeits",
                "failed": True,
                "reason": f"Brand {brand} has {complaints} complaints",
            }
        
        # Check 2: Price too low?
        # (Heuristic: counterfeits are often 50% below MSRP)
        product = txn["product"]
        MSRP = await self.product_db.get_msrp(product)
        seller_price = txn["price"]
        
        if seller_price < MSRP * 0.5:
            return {
                "check": "counterfeits",
                "failed": True,
                "reason": f"Price {seller_price} is 50% below MSRP {MSRP}",
            }
        
        return {
            "check": "counterfeits",
            "failed": False,
        }

# Parallel execution model
async def parallel_screening():
    """All checks run in parallel"""
    
    # Latency budget: 100ms total
    # With parallelization:
    # - sanctions: 20ms
    # - fraud: 30ms (slowest)
    # - aml: 15ms
    # - export_controls: 10ms
    # - counterfeits: 15ms
    # Total: max(20, 30, 15, 10, 15) = 30ms (well under budget)
    
    # Without parallelization: 20+30+15+10+15 = 90ms (barely fits)
    # Parallel is more resilient (if one check is slow, others finish)

# Scale implications
# 2B transactions per day
# 30ms screening per transaction
# = 2B * 30ms = 60B milliseconds = 16.7M seconds = 193 days of compute per day
# With parallelization: ~30x reduction in wall-clock time

# On 10,000 screening instances (parallel), this is:
# 60B ms / 10,000 instances = 6M ms = 1.6 hours of CPU per instance
# Very achievable
```

**Why This Works:**

- Parallel screening means all checks run simultaneously, not sequentially.
- Hard-block checks (sanctions) are checked first. If they fail, stop immediately.
- Soft-block checks (fraud) are escalated, not blocked.
- At 2B transactions per day, this saves billions in latency.

**What to Learn:** At scale, parallelization is not a nice-to-have; it's required. Every ms saved per transaction scales to millions of dollars per year.

---

### 3. DoorDash + Knowledge Graph: Hierarchical Product Search

**The Problem:** With 10M+ items, a simple keyword search returns hundreds of results. How do you surface the right item without users scrolling forever?

**Architecture Decision:**

```python
# Knowledge graph: hierarchical understanding of products

class FoodKnowledgeGraph:
    """Hierarchical product understanding"""
    
    def __init__(self):
        # Entities: restaurants, cuisines, dishes, ingredients
        # Relations: "serves", "contains", "is_popular_at", "is_seasonal"
        
        self.graph = {
            "restaurants": {},
            "cuisines": {},
            "dishes": {},
            "ingredients": {},
        }
    
    async def infer_user_intent(self, query: str) -> dict:
        """What does user REALLY want?"""
        
        # Example: "Thai green curry near me, under $20"
        
        parsed = {
            "cuisine": "Thai",
            "dish": "green curry",
            "location": "current_location",
            "price_max": 20,
            "delivery_time_max": None,
        }
        
        # Use knowledge graph to expand
        # "Thai green curry" -> restaurants that serve it
        
        candidates = await self.find_candidates(parsed)
        
        # Rank by:
        # 1. Exact match (has dish on menu)
        # 2. Nearby (distance)
        # 3. Price (under $20)
        # 4. Delivery time
        
        ranked = await self.rank_by_relevance(candidates, parsed)
        
        return {
            "intent": parsed,
            "candidates": ranked[:20],  # Top 20
        }

# In practice
# User search: "green curry"
# Without graph: 5000 results (any restaurant with "green" or "curry")
# With graph: 50 results (restaurants that specifically serve Thai green curry)

# User scroll: "I want the fancy one"
# System inference: "User wants mid-to-high end restaurant"
# Rerank: put upscale restaurants first
```

**Why This Works:**

- Knowledge graph enables semantic search (not just keyword matching).
- Hierarchical structure reduces result set from thousands to tens.
- Reranking is cheap once candidates are filtered.

**What to Learn:** At 10M+ items, a flat index is unusable. Hierarchical understanding (via knowledge graphs or taxonomies) is required.

---

### 4. Booking.com — Partner-Guest Messaging Automation

**The Problem:** Booking.com has millions of partnerships (hotels, vacation rentals). Guests message partners with questions. Partners are small businesses, often slow to respond. Agents can auto-respond to common questions. But: agents can never make commitments on behalf of partners.

**Architecture Decision:**

```python
# Booking.com's "suggested response" pattern
# Agent writes draft; partner approves before sending

class BookingMessagingAgent:
    """Compose message drafts; humans approve"""
    
    async def handle_guest_inquiry(
        self,
        inquiry: dict,
        property_id: str,
    ) -> dict:
        """Respond to guest question"""
        
        # Step 1: Classify inquiry type
        inquiry_type = await self._classify(inquiry["message"])
        
        # Step 2: Generate response draft
        if inquiry_type == "simple":
            # Simple questions: auto-respond (no human needed)
            response = await self._auto_respond(inquiry_type, inquiry)
            return {
                "status": "sent",
                "response": response,
                "human_review": False,
            }
        
        else:
            # Complex questions: suggest response (human reviews)
            suggested = await self._suggest_response(
                inquiry_type,
                inquiry,
                property_id
            )
            
            return {
                "status": "pending_review",
                "suggested_response": suggested,
                "human_review": True,
                "review_timeout_hours": 1,  # Partner must review in 1 hour
            }
    
    async def _classify(self, message: str) -> str:
        """What type of inquiry is this?"""
        
        # Simple: "What time is check-in?"
        # Simple: "Do you allow pets?"
        # Complex: "Can you negotiate the price?"
        # Complex: "I have a medical condition, what accommodations?"
        
        simple_keywords = [
            "check-in time",
            "check-out time",
            "wifi password",
            "parking",
            "pets",
            "smoking",
            "breakfast",
        ]
        
        if any(kw in message.lower() for kw in simple_keywords):
            return "simple"
        
        return "complex"
    
    async def _auto_respond(self, inquiry_type: str, inquiry: dict) -> str:
        """Respond to simple inquiries immediately"""
        
        # Template-based, not LLM
        # (Deterministic, safe)
        
        if "check-in" in inquiry["message"].lower():
            return "Check-in is at 3:00 PM. You can request early check-in here: [link]"
        
        if "pet" in inquiry["message"].lower():
            return "We welcome pets! There is a $50 pet fee. Please let us know about your pet when you arrive."
        
        # Fallback
        return "Thank you for your question. The property owner will respond soon."
    
    async def _suggest_response(
        self,
        inquiry_type: str,
        inquiry: dict,
        property_id: str,
    ) -> str:
        """Suggest response to complex inquiry"""
        
        # Gather property information
        property_info = await self.db.get_property(property_id)
        
        # Generate suggestion
        suggestion = f"""
        Thank you for your inquiry about {inquiry["subject"]}.
        
        [Agent suggestion based on property policies]
        
        Best regards,
        {property_info["name"]}
        """
        
        return suggestion
    
    async def partner_review(self, suggestion_id: str) -> dict:
        """Partner approves or edits"""
        
        # UI shows suggestion, partner can:
        # 1. Approve (send as-is)
        # 2. Edit (modify and send)
        # 3. Reject (don't send)
        
        partner_decision = await self.get_partner_decision(suggestion_id)
        
        if partner_decision["action"] == "approve":
            # Send immediately
            await self.send_message(suggestion_id, partner_decision["text"])
            return {"status": "sent"}
        
        elif partner_decision["action"] == "edit":
            # Send edited version
            edited_text = partner_decision["edited_text"]
            await self.send_message(suggestion_id, edited_text)
            return {"status": "sent"}
        
        else:
            # Reject
            return {"status": "rejected"}

# Key point
# Agent writes the draft. Partner owns the commitment.
# This satisfies: guests get fast responses, partners maintain control.
```

**Why This Works:**

- Guests get fast responses (auto-respond for simple questions).
- Partners maintain control (can edit before sending).
- Agents don't make commitments on behalf of partners.

**What to Learn:** In multi-stakeholder systems, agents should be advisors, not executors. Suggestions are fast; commitments require human approval.

---

## Key Design Question

**DoorDash runs LLMs over 10M+ products — how to make it fast AND cheap?**

My answer:

```python
class ScalableRecommendationSystem:
    """Fast + cheap at 10M items"""
    
    async def get_recommendation(
        self,
        user_id: str,
        context: dict,
        budget_ms: int = 100,
        budget_cents: float = 0.001,  # $0.00001 per request
    ) -> list[dict]:
        """Satisfy both latency and cost constraints"""
        
        # Strategy: Narrow the search space as fast as possible
        
        # Step 1: Prune to relevant restaurants (10K -> 100)
        # Criteria: cuisine, location, price, hours open
        # Cost: negligible (index lookup)
        # Latency: <5ms
        
        pruned = await self._prune_by_criteria(user_id, context)
        
        # Step 2: Rank within pruned set (100 -> 10)
        # Criteria: distance, delivery time, rating, user history
        # Cost: moderate (lightweight ML model)
        # Latency: 20-30ms
        
        ranked = await self._rank_within_pruned(pruned, user_id, context)
        
        # Step 3: Personalize within top 10 (optional)
        # Criteria: user preference, mood, occasion
        # Cost: high (expensive model)
        # Latency: expensive
        # Only run for premium users or if budget allows
        
        if budget_ms > 60 and context.get("is_premium"):
            personalized = await self._personalize_top_10(
                ranked,
                user_id,
                context,
            )
            return personalized
        
        return ranked
    
    async def _prune_by_criteria(self, user_id: str, context: dict) -> list:
        """Index lookup: very fast"""
        
        # Query: restaurant index
        # WHERE cuisine = context.cuisine
        #   AND open_at(context.time)
        #   AND price <= context.price_max
        #   AND distance(location) < 10km
        
        # This is a database index lookup (B-tree), not ML
        # Cost: $0.0001 per call
        # Latency: 3-5ms
        
        pruned = await self.restaurant_index.query(
            cuisine=context.cuisine,
            price_max=context.price_max,
            location=context.location,
            open_at=context.time,
        )
        
        return pruned  # ~100 restaurants
    
    async def _rank_within_pruned(self, pruned: list, user_id: str, context: dict) -> list:
        """Lightweight ranking model"""
        
        # Features for each restaurant:
        # 1. Distance from user
        # 2. Delivery time estimate
        # 3. Rating (avg stars)
        # 4. User has ordered from before?
        # 5. How many 5-star reviews did this user give?
        
        # Model: XGBoost (lightweight, pre-computed features)
        # Inference time: ~1ms per restaurant
        # Cost: $0.0008 per call (100 restaurants * $0.000008 per inference)
        
        scored = []
        for restaurant in pruned:
            # Fetch features (cached)
            features = await self._get_cached_features(restaurant.id)
            
            # Score (model inference)
            score = await self.ranking_model.predict(features)
            
            scored.append((restaurant, score))
        
        # Return top 10
        ranked = sorted(scored, key=lambda x: -x[1])
        return [r[0] for r in ranked[:10]]
    
    async def _personalize_top_10(self, ranked: list, user_id: str, context: dict) -> list:
        """Expensive personalization (optional)"""
        
        # Use a large model to reorder top 10
        # This is expensive (~$0.01 per call)
        # Only do it for premium users
        
        features = await self._extract_complex_features(
            ranked,
            user_id,
            context
        )
        
        reordered = await self.personalization_model.rerank(
            ranked,
            features
        )
        
        return reordered

# Economics analysis
class EconomicsAnalysis:
    def cost_breakdown(self):
        return {
            "prune": 0.0001,        # Index lookup
            "rank": 0.0008,         # Lightweight model
            "personalize": 0.01,    # Expensive model (optional)
            "total": 0.0109,        # Per call (if personalization)
        }
    
    def latency_breakdown(self):
        return {
            "prune": 5,             # ms
            "rank": 25,             # ms
            "personalize": 50,      # ms (optional)
            "total": 80,            # ms (if personalization)
        }
    
    def can_afford_personalization(self):
        # Budget: $0.001 per request
        # Personalization cost: $0.01 per request
        # NO: Can't afford for all users
        
        # Solution:
        # - Only personalize premium users (5%)
        # - Or personalize every Nth request (probabilistic)
        # - Or personalize only if user is "high value"
        
        return False

# Result
# - For 95% of users: fast (50ms) + cheap ($0.0009)
# - For 5% premium: slow (100ms) + expensive ($0.0108)
# - Global average: 52ms + $0.001 per request
# - At 10M requests/day: 5.2M ms = 1.4 hours of compute, $10K/day

# Compared to naive approach:
# - If you used big model for everyone: 500ms + $0.01 per request
# - Cost would be $100K/day (10x more expensive!)
```

---

## Cross-Domain Lessons

1. **Multi-tier is the primary architecture, not a fallback.**
   - Tier 1 (cache) handles 70%.
   - Tier 2 (lightweight ML) handles 25%.
   - Tier 3 (expensive reasoning) handles 5%.
   - This distribution means average latency is Tier 2's time, not Tier 3's.

2. **Latency compounds into revenue loss.**
   - Every 100ms slower = conversion loss.
   - At billion-user scale, this is millions per day.
   - Design for <50ms is not a luxury; it's a requirement.

3. **Parallelization saves orders of magnitude.**
   - Running 5 checks in parallel (30ms each) = 30ms total, not 150ms.
   - This is not micro-optimization; it's 5x speed improvement.

4. **Narrow the search space before applying ML.**
   - 10M items → 100K after basic pruning → 100 after filtering → 10 after ranking.
   - Cost is exponential if you use ML on 10M items.
   - Cost is linear if you prune first.

5. **Agents augment, not replace, human decision-making.**
   - Auto-respond to simple questions.
   - Suggest responses to complex questions.
   - Never make commitments on behalf of humans.

