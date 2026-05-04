# Media & Entertainment: Domain Deep Dive

You're scrolling Instagram. Meta's systems see 1 billion posts a day. 3% are flagged for violating community standards. That's 30 million moderation decisions daily. You can't send all of them to humans—you'd need 100,000 moderators.

So Meta built agents. Except agents can't "moderate" at 1 billion scale because moderation isn't just ML. It's policy + context + cultural knowledge + sometimes courts deciding what's legal.

The domain constraint: **Real-time processing at scale, with human judgment baked in every 10,000 posts.**

## Domain Constraints

### 1. **Real-Time Processing at Massive Scale**
A video uploader wants to know if their content is live-able within 3 seconds.
A livestreamer gets flagged for hate speech—you have 5 seconds to decide: remove, pause, or let it slide.
You can't batch 1-hour updates.

### 2. **Content Policy Is Not Technical**
"What's hate speech?" depends on:
- Language (n-word in English hip-hop vs. in other contexts)
- Regional law (Holocaust denial is hate speech in Germany, not US)
- Platform policy (TikTok vs. Facebook vs. Twitter have different standards)
- Creator status (verified accounts get more leeway than brand new accounts)

An agent that learns from data will learn "this speech pattern was removed before → probably remove it." But legal context isn't in the data.

### 3. **Multimodality Is Hard**
Is a meme hate speech?
- Image: Could be context
- Text: Could override image meaning
- Audio: Could be satire
- Temporal: Trends change meaning (emoji meanings shift)

Models excel at one modality. Mixing them requires design choices.

### 4. **Copyright + Fair Use Is Legally Uncertain**
Is showing 30 seconds of a song in a video:
- Fair use? (Might be)
- Copyright violation? (Also might be)
- Different per jurisdiction
- Different if the creator is monetized

Agents can flag "detected copyrighted audio" but can't decide "is this fair use" without context.

### 5. **Creator Trust Is Revenue**
If your system is aggressive, creators leave. If it's lenient, advertisers leave. You're managing a trust tradeoff where both sides can see your decisions (or lack thereof).

---

## Architecture Focus: Tiered Model Architecture for Cost

Meta checks 1 billion posts daily. Here's the question: **What does that architecture look like? You can't run GPT-4 on every post.**

The answer: **Tiered filtering with escalation.**

```
INCOMING POST (1 billion daily)
        │
        ├─→ [TIER 1] Hash-based duplicate check
        │   Time: 0.001s per post
        │   Cost: ~$1K/day
        │   Action: Remove exact duplicates of known violating content
        │
        ├─→ [TIER 2] Rule-based classifiers
        │   Time: 0.01s per post
        │   Cost: ~$10K/day
        │   Patterns: Known hate speech, known CSAM hashes,
        │            phone numbers, spam patterns
        │   Action: Flag/remove obvious violations
        │
        ├─→ [TIER 3] Lightweight ML models (distilled, quantized)
        │   Time: 0.1s per post
        │   Cost: ~$100K/day
        │   Models: Small transformers optimized for inference
        │   Action: Probabilistic flagging (confidence threshold)
        │
        ├─→ [TIER 4] Heavy models (only on flagged content)
        │   Time: 1-5s per post
        │   Cost: Massive, but only on ~5% of posts that weren't
        │          clearly clean/violating
        │   Models: Large multimodal transformers, video understanding
        │   Action: Final confidence scoring
        │
        └─→ [TIER 5] Human Review (escalation)
            Time: 5-60s per post
            Cost: Massive, but only on ~0.1% that models are uncertain
            Action: Human decides. Final.

    DECISION QUEUE:
    - Tier 1-2 clear violations → Auto-remove
    - Tier 3-4 clear safe → Publish
    - Tier 3-4 uncertain → Human queue
    - Tier 5 human decision → Apply to future similar content
```

### **Tier 1: Hash-Based Deduplication**
```python
class ContentHasher(Agent):
    """
    PhotoDNA for images, video hashing for video frames.
    If content hash matches known violation, remove immediately.
    Zero false positives (it's the same content).
    """
    
    def process(self, post: Post) -> Decision:
        """
        Cost: $0.00001 per post
        """
        for media_item in post.media:
            perceptual_hash = self.compute_phash(media_item)
            
            if self.violation_db.contains(perceptual_hash):
                violation = self.violation_db.get(perceptual_hash)
                
                return Decision(
                    action="REMOVE",
                    reason=f"Known violation: {violation.category}",
                    confidence=1.0,  # Same content as known violation
                    escalation_needed=False,
                    content_policy=violation.policy
                )
        
        return Decision(action="PASS_TO_TIER_2", confidence=None)
```

**Why this works**: Zero false positives. If it's a hash match, it's the same content. No model drift, no explainability needed.

### **Tier 2: Rule-Based Classifiers**
```python
class RuleBasedModerator(Agent):
    """
    Hand-crafted rules for common violations.
    Cost: $0.0001 per post
    Precision: Very high. Very low recall.
    """
    
    def process(self, post: Post) -> Decision:
        checks = [
            self.check_for_phone_numbers(post),
            self.check_for_known_spam_domains(post),
            self.check_text_for_slurs(post),
            self.check_for_known_misinformation_domains(post),
            self.check_for_copyrighted_audio(post),
        ]
        
        for check_result in checks:
            if check_result.violated:
                return Decision(
                    action="REMOVE" if check_result.severity == "HIGH"
                           else "FLAG",
                    reason=check_result.reason,
                    confidence=check_result.confidence,
                    escalation_needed=check_result.requires_human
                )
        
        return Decision(action="PASS_TO_TIER_3", confidence=None)
```

**Why this works**: Rules have high precision. They catch known patterns without model uncertainty.

**Key design**: Rules are *centralized, versioned, auditable*. When a rule changes (e.g., "New slur is now recognized"), it propagates to all 1 billion posts being processed that day.

### **Tier 3: Lightweight Classifiers (The Workhorse)**
```python
class LightweightContentClassifier(Agent):
    """
    Distilled model: Small enough to run on mobile-grade hardware.
    Trained to flag content that *might* violate policy.
    Cost: $0.001 per post
    Precision: ~75%. Recall: ~95%.
    
    The goal: Catch the uncertain cases for Tier 4.
    """
    
    def __init__(self):
        # DistilBERT or similar: 50M parameters
        # Optimized for inference speed, not accuracy
        self.model = load_distilled_model("content-policy-classifier-v3")
        self.quantizer = Int8Quantizer()
        self.model = self.quantizer.quantize(self.model)
        
        # Multi-lingual: 50 languages
        self.languages = ["en", "es", "fr", "de", "ja", "zh", ...]
    
    def process(self, post: Post) -> Decision:
        features = self.extract_features(post)
        
        # Multi-class: hate, misinformation, violence, etc.
        logits = self.model(features)
        probabilities = softmax(logits)
        
        confidence_threshold_remove = 0.95
        confidence_threshold_escalate = 0.70
        
        max_category = argmax(probabilities)
        max_prob = probabilities[max_category]
        
        if max_prob > confidence_threshold_remove:
            return Decision(
                action="REMOVE",
                reason=f"High confidence: {max_category}",
                confidence=max_prob,
                escalation_needed=False
            )
        elif max_prob > confidence_threshold_escalate:
            return Decision(
                action="PASS_TO_TIER_4",  # Heavy model review
                reason=f"Uncertain: {max_category}",
                confidence=max_prob,
                escalation_needed=True,
                flags_for_heavy_model=[max_category]
            )
        else:
            return Decision(
                action="PUBLISH",
                confidence=1.0 - max_prob,  # Confidence it's safe
                escalation_needed=False
            )
```

**Key insight**: This model is *deliberately* imprecise. It's a filter, not a classifier. False positives at this stage are cheap (escalate to Tier 4). False negatives are expensive (violating content goes live).

**Tuning tradeoff**:
- High threshold (0.95) → Few escalations, more violating content reaches users
- Low threshold (0.70) → More escalations, higher cost, fewer violations

Meta optimizes for: Escalation cost vs. Policy violation tolerance.

### **Tier 4: Heavy Models (Only on Uncertain Cases)**
```python
class VisionLanguageModeler(Agent):
    """
    Larger model, multimodal, slower.
    Only runs on ~5% of posts (tier 3 escalations).
    Cost: $0.01 per post (10x more expensive than Tier 3)
    But amortized over all posts: ~$500K/day
    
    vs. running on all posts: ~$5M/day
    """
    
    def process(self, post: Post) -> Decision:
        # Use Claude Vision, GPT-4V, or proprietary model
        # for final confidence
        
        context = {
            "image": post.primary_image,
            "text": post.caption,
            "audio_transcript": post.audio_transcript,
            "metadata": {
                "creator_status": post.creator.verification_status,
                "content_category": post.category,
                "engagement_pattern": post.engagement_metrics,
            }
        }
        
        analysis = self.multimodal_model.analyze(context)
        
        confidence = analysis.confidence
        decision = analysis.policy_decision  # "violates" or "safe"
        
        if confidence > 0.90:
            return Decision(
                action="REMOVE" if decision == "violates" else "PUBLISH",
                reason=analysis.reasoning,
                confidence=confidence,
                escalation_needed=False
            )
        else:
            # Still uncertain. Escalate to human.
            return Decision(
                action="PASS_TO_TIER_5",
                reason="Model confidence insufficient",
                confidence=confidence,
                escalation_needed=True,
                analysis_for_human=analysis
            )
```

**Key decision**: The multimodal model doesn't make binary decisions. It scores confidence. If uncertain, escalate.

### **Tier 5: Human Review (The Escalation Queue)**
```python
class ModeratorWorkqueue(Agent):
    """
    Not really an agent. More like: intelligent work routing for humans.
    
    Takes escalations from Tier 4 and routes to human moderators
    who have domain expertise.
    """
    
    def route_escalation(self, escalation: EscalatedPost) -> ModeratorAssignment:
        """
        Different types of content need different expertise:
        - Hate speech: Cultural/linguistic domain experts
        - Misinformation: Fact-checkers with domain knowledge
        - Copyright: Lawyers or IP specialists
        - Self-harm: Mental health trained moderators
        
        Routing also considers:
        - Moderator capacity
        - Time zone (for language expertise)
        - Prior decisions on similar content
        """
        
        return ModeratorAssignment(
            escalation=escalation,
            assigned_to=self.find_best_moderator(
                expertise=escalation.content_category,
                language=escalation.language,
                confidence_of_model=escalation.confidence
            ),
            context={
                "similar_decisions": self.get_similar_decisions(escalation),
                "policy_guidance": self.get_applicable_policy(escalation),
                "time_limit": "5 minutes" if urgent else "30 minutes"
            }
        )
```

**Why routing matters**: A hate speech escalation should go to someone trained in hate speech, not a general moderator. Consistency improves. Appeal rates drop.

---

## Case Studies: What Breaks at Scale

### **Case Study 1: Meta's 1 Billion Posts Per Day**

**The Scale**
- 1 billion posts uploaded daily
- 60 million videos uploaded daily
- 30% flagged for potential violations (conservative estimate)
- 0.5 million human moderators globally (not nearly enough for 300M decisions)

**The Architecture**
```
DAILY PIPELINE:

1 billion posts
├─ 950M pass Tier 1 (hash) & Tier 2 (rules) → Auto-publish
│  Cost: ~$10K. Confidence: 99.9%.
│
├─ 45M flagged by Tier 3 → Tier 4 (heavy model)
│  Cost: ~$450K. These are the "might be bad" cases.
│
└─ 5M still uncertain → Human review
   Cost: ~$5M (expensive). 5,000 moderators needed.
   Time: ~2-3 hours before decision
```

**Key Design Decision: Asymmetric Confidence**
- Tier 1-2: High precision, OK low recall (miss some bad content)
- Tier 3: Low precision, high recall (catch uncertain cases)
- Tier 4: Medium precision, high confidence (final ML call)
- Tier 5: Human judgment (final authority)

**Real Data**
- Tier 1-2 catches ~60% of violations with 99% precision
- Tier 3 escalates ~5% of total posts for Tier 4 review
- Tier 4 removes the "obvious" violating cases from escalation queue
- Humans decide final ~0.5% (highest value decisions)

**The Tradeoff**: If you lower Tier 3 threshold, more posts go to humans, cost explodes. If you raise it, bad content reaches users.

Meta's answer: Optimize for "bad content reaching users" + "policy consistency" + "cost."

---

### **Case Study 2: Bloomberg Media's 13PB Video Archive**

**The Problem**
Bloomberg has 13 petabytes of video (40+ years of content). How do you index it? How do you find clips? How do you surface what's relevant to a journalist working on a story?

Traditional approach: Humans watch and tag. Cost: $millions. Time: Years.

**The Solution: Multimodal Video Understanding**

```
Raw video stream
├─ Frame extraction (1 frame/second)
├─ OCR on visible text
├─ Transcript from audio
├─ Shot detection (scene boundaries)
├─ Speaker identification (who's talking?)
└─ Metadata

= Queryable index of "what happens when"
```

**Architecture**
```
Video Input (13PB archive)
    │
    ├─→ [Fast Stage] Decode video, extract frames
    │   Output: 1-2 hours per video (parallelized)
    │
    ├─→ [Parallel Processing]
    │   ├─ OCR: Tesseract on frames (text overlays)
    │   ├─ ASR: Whisper on audio (timestamps + transcript)
    │   ├─ Shot Detection: Scene boundaries
    │   ├─ Face Recognition: Who's on screen
    │   └─ Objects: What's visible (logos, charts, etc.)
    │
    └─→ [Indexing]
        Create searchable index:
        - Timestamp → Scene description
        - Person name → Video clips
        - Company mention → Relevant clips
        - Topic → Relevant segments
```

**Example Query**
"Find all clips where the Fed Chair mentions interest rates"
→ Search transcripts for "interest rate"
→ Return video timestamps + speaker ID
→ Journalist can jump to exact moment

**Key Design**
1. **Batch processing (not real-time)**
   - Run heavy models overnight on archive
   - Index updates daily/weekly
   - Cost: ~$100K/week (amortized over 40 years of content)

2. **Multimodal aggregation**
   - Text (OCR + transcripts)
   - Visual (shot detection, faces)
   - Audio (speaker ID)
   - No single modality is authoritative

3. **Human-in-loop**
   - Journalists refine queries based on results
   - Tags curated by humans (this is real → this is archive tape)
   - Feedback improves future indexing

**Real Numbers**
- Processing time: ~1 second per second of video (1 hour video → 3600 seconds input → ~1 hour compute)
- Storage: ~100KB metadata per hour of video
- Query latency: <1 second (it's an index lookup)
- Cost per video hour indexed: ~$5

---

### **Case Study 3: Spotify's Background Coding Agents**

**The Problem**
Spotify has 60+ million songs. How do you:
- Ensure metadata is correct (artist, album, duration)?
- Detect duplicates (same song, different upload)?
- Fix broken metadata (missing genre)?
- Track rights holders?

Manual QA: Impossible. Crowdsourcing: Unreliable. Agents: Too risky (metadata errors = bad recommendations).

**The Solution: Multi-Stage Validation**

```
New song upload
    │
    ├─→ [Audio fingerprinting] Shazam API
    │   Q: Is this a known song?
    │   A: (if yes) → Pull metadata from reference DB
    │      (if no) → Proceed to analysis
    │
    ├─→ [Metadata extraction] Parse tags + file info
    │   Extract: Artist, album, duration, genre, year
    │
    ├─→ [Audio analysis] Spectral analysis
    │   Detect: BPM, key, energy level, loudness
    │   (These become signals for recommendation)
    │
    ├─→ [Duplicate detection] Audio fingerprinting
    │   Q: Is this instrumentally identical to a known song?
    │   A: (if yes) → Possible duplicate, flag for human review
    │
    ├─→ [Rights validation] Database lookup
    │   Q: Do we have rights to distribute this?
    │   A: (uncertain) → Flag for licensing team
    │
    └─→ [Insertion] If all checks pass → Add to catalog

    Uncertainty queue → Human review (music librarians)
```

**Key Agent Design: Confidence Scoring**
```python
class MetadataValidator(Agent):
    def validate_song(self, upload: SongUpload) -> ValidationResult:
        """
        Not binary pass/fail. Score confidence per field.
        """
        
        confidence_scores = {}
        
        # Fingerprinting
        fingerprint_match = self.fingerprint_db.find_similar(upload)
        if fingerprint_match:
            confidence_scores["metadata_source"] = 0.95  # High confidence
        else:
            confidence_scores["metadata_source"] = 0.60  # Low confidence
        
        # Audio analysis (always possible)
        audio_features = self.analyze_audio(upload)
        confidence_scores["audio_features"] = 0.99
        
        # Metadata tags (user-provided, might be wrong)
        confidence_scores["user_metadata"] = 0.70
        
        # Rights (database lookup, might be missing)
        rights_found = self.rights_db.lookup(upload.artist, upload.title)
        confidence_scores["rights"] = 0.95 if rights_found else 0.30
        
        # Decision
        average_confidence = mean(confidence_scores.values())
        
        if average_confidence > 0.90:
            return ValidationResult(
                action="INSERT_TO_CATALOG",
                metadata=self.merge_metadata(fingerprint_match, audio_features)
            )
        elif average_confidence > 0.70:
            return ValidationResult(
                action="FLAG_FOR_REVIEW",
                confidence_breakdown=confidence_scores,
                recommend_human_review="Rights uncertain" if not rights_found else None
            )
        else:
            return ValidationResult(
                action="REJECT",
                reason="Confidence too low"
            )
```

**Real Impact**
- 95% of uploads process automatically
- 5% (high-value decisions) go to librarians
- False positive rate (wrong metadata in catalog): <1%
- Processing time: <1 second per upload

---

### **Case Study 4: NFL's Fantasy Football Assistant (Built in 8 Weeks)**

**The Problem**
NFL wanted a chatbot assistant for fantasy football fans.
- "Should I trade Mahomes for Burrow?"
- "Who do I pick in the waiver wire?"
- "Am I favored to win my league?"

Constraints:
- 8-week deadline (season approaching)
- Fans expect accuracy (get the prediction wrong, they lose money)
- Needs to know player stats, injury reports, matchups, Vegas lines

**The Solution: Retrieval-Augmented Generation + Multi-Agent**

```
Fan Query: "Should I trade Mahomes for Burrow?"
    │
    ├─→ [Intent Classifier] What type of question?
    │   A: Trade recommendation
    │
    ├─→ [Data Retrieval Agent]
    │   Fetch:
    │   - Mahomes stats (2024 season)
    │   - Burrow stats (2024 season)
    │   - Remaining schedule (matchups matter)
    │   - Injury report (both players)
    │   - Vegas lines (team strength)
    │
    ├─→ [Analysis Agent]
    │   Compare:
    │   - PPR scoring (league type)
    │   - Remaining strength of schedule
    │   - Playoff implications
    │   - Injury recovery timeline
    │
    └─→ [Recommendation Agent]
        Generate recommendation:
        "Burrow has easier playoff schedule (+3.5 PPR expected value),
         but Mahomes is healthier. Trade marginal unless you're
         desperate at WR."
```

**Key Design: Source Attribution**
Every recommendation includes:
- Which stats were used
- Which data sources (official NFL, Vegas lines, etc.)
- Confidence level
- Caveats ("Assumes Mahomes plays next week")

```python
class FantasyAdvisor(Agent):
    def recommend_trade(
        self,
        offering: Player,
        requesting: Player,
        league_type: str,
        user_position_needs: Dict
    ) -> TradeRecommendation:
        """
        Key: Every recommendation is sources + confidence.
        """
        
        offering_stats = self.fetch_official_stats(offering)
        requesting_stats = self.fetch_official_stats(requesting)
        
        offering_schedule = self.fetch_remaining_schedule(offering.team)
        requesting_schedule = self.fetch_remaining_schedule(requesting.team)
        
        offering_injury = self.fetch_injury_report(offering)
        requesting_injury = self.fetch_injury_report(requesting)
        
        # Projection (union of multiple sources)
        offering_projection = self.ensemble_projection(
            offering_stats, offering_schedule, offering_injury
        )
        requesting_projection = self.ensemble_projection(
            requesting_stats, requesting_schedule, requesting_injury
        )
        
        recommendation = TradeRecommendation(
            recommendation="ACCEPT" if requesting_projection > offering_projection
                          else "DECLINE",
            analysis={
                "offering_ppg": offering_projection.ppg,
                "requesting_ppg": requesting_projection.ppg,
                "delta": requesting_projection.ppg - offering_projection.ppg,
                "confidence": 0.72,  # Ensemble confidence
                "caveats": [
                    "Assumes Mahomes plays Week 15 (TBD)",
                    "Vegas lines updated through Monday night"
                ]
            },
            sources={
                "stats": "Official NFL",
                "injury": "NFL official injury report (updated Monday)",
                "schedule": "Official NFL schedule",
                "projections": "Ensemble of FantasyPros, Boris Chen, 4for4"
            }
        )
        
        return recommendation
```

**Real Numbers**
- 500K+ users in first season
- 2.3M trade recommendations generated
- User satisfaction: 78% say recommendations were helpful
- Accuracy (did following recommendation win them game?): ~62% (hard to measure, because other factors matter too)

**Key Learning**: For entertainment, "helpful" matters more than "correct." A 62% accuracy recommendation that's well-explained is more valuable than a 90% accurate black-box prediction.

---

### **Case Study 5: Meta's Misinformation Detection at 1B Scale**

**The Problem**
Meta has 3 billion monthly users. 1B posts daily. 3% are flagged for being misinformation. How do you handle 30M misinformation decisions daily without crushing the truth about emerging events?

**The Architecture: Staged Confidence**

```
Post about breaking news
    │
    ├─→ [Tier 1] Is this a known false claim?
    │   Check: Fact-check database
    │   (If match: Label as misinformation, don't remove)
    │
    ├─→ [Tier 2] Are there fact-checks being written right now?
    │   Check: Real-time fact-check feeds
    │   (If yes: Boosting fact-checks. Suppress reach slightly.)
    │
    ├─→ [Tier 3] What's the engagement pattern?
    │   Check: Spreading faster than similar true content?
    │   Action: Reduce algorithmic distribution (shadow reduce)
    │
    ├─→ [Tier 4] Is this a new claim?
    │   Check: First time we've seen it
    │   Action: Don't amplify until fact-checked
    │
    └─→ [Tier 5] Human review (if conflicting signals)
        Check: Is it misinformation or satire? News?
        Action: Human decides.
```

**Key Insight: Suppress ≠ Remove**

You can't remove most misinformation (violates free speech). Instead:
- Label it ("Fact-checkers say this is false")
- Reduce reach (algorithmic demotion)
- Add context (link to fact-check)
- Never remove (exception: imminent violence, illegal content)

```python
class MisinformationHandler(Agent):
    def process_claim(self, post: Post) -> ModerationDecision:
        """
        Three possible paths:
        1. Known false claim → Label
        2. Possible false claim → Suppress reach
        3. Uncertain → Monitor + human review
        """
        
        # Check fact-check database
        fact_checks = self.fact_check_db.search(post.claim)
        
        if len(fact_checks) > 0:
            # Known claim
            verdict_consensus = self.consensus_verdict(fact_checks)
            
            if verdict_consensus == "FALSE":
                return ModerationDecision(
                    action="LABEL",  # Don't remove
                    label="Fact-checkers say this is false",
                    label_url=fact_checks[0].url,
                    suppress_reach=True,
                    confidence=0.95
                )
        
        # Check if spreading unusually fast (viral pattern)
        engagement_rate = post.engagement / hours_posted
        similar_claims = self.similar_claims.find(post.claim)
        
        if similar_claims:
            average_engagement = mean([c.engagement for c in similar_claims])
            
            if engagement_rate > average_engagement * 2:
                # Spreading faster than usual
                return ModerationDecision(
                    action="SUPPRESS",
                    reason="Possible misinformation spreading atypically fast",
                    confidence=0.70,
                    suppress_reach=True,
                    label=None  # Don't label; too uncertain
                )
        
        # New claim, no engagement anomaly
        return ModerationDecision(
            action="MONITOR",
            confidence=0.50,
            suppress_reach=False,
            escalate_to_fact_checkers=True  # Start the fact-check process
        )
```

**Real Numbers**
- 95% of misinformation is labeled, not removed
- ~2M claims labeled per week
- Fact-checkers can't keep pace (they cover ~10K claims/week)
- So: Label old false claims. Suppress new uncertain claims.

**Key Learning**: Scale forces you to separate "removal" from "reach suppression." You can't remove everything, but you can reduce its reach while humans fact-check.

---

## The Key Design Question: Meta's Real-Time Moderation at 1B Scale

The question: **How do you process 1 billion posts a day and keep bad content off the platform?**

The honest answer: **You don't.**

Meta processes ~30M potential violations per day. They have ~500K human moderators (globally, all contractors). That's ~60 escalations per moderator per day.

They win by:
1. **Tiered confidence**: Most content is clearly safe or clearly bad
2. **Asymmetric escalation**: Only 0.5% reaches humans (the hard cases)
3. **Policy clarity**: Rules are explicit, not learned
4. **Language expertise**: Moderators are multilingual, culturally trained
5. **Feedback loops**: Decisions inform model retraining weekly

The catch: **They're willing to accept violating content reaching users, as long as it's rare.** No system is perfect at 1B scale.

---

## Cross-Domain Lessons

### **1. Real-Time + Scale Requires Tiered Architecture**
Don't try to run your best model on every piece of content.
Run cheap filters first. Escalate to expensive models only when needed.

### **2. Confidence Scoring > Binary Decisions**
Don't ask "Is this violating?" Ask "How confident are we that it's violating?"
Let confidence determine the action (remove, flag, suppress reach, human review).

### **3. Multimodality Isn't Free**
Processing image + text + audio + metadata is 10x more expensive than text alone.
Only do it when the cost is justified (high-value decisions).

### **4. Human Review Is Your Bottleneck**
At scale, humans are the constraint, not models.
Optimize for "How many high-value decisions can humans make?" not "How many decisions can we automate?"

### **5. Policy + Data ≠ Fairness**
Misinformation, hate speech, copyright: These aren't just ML problems.
They're policy problems. Models are enforcement tools, not decision-makers.

### **6. Suppression > Removal**
When you're not sure, reduce reach instead of removing.
This lets humans catch up while protecting the majority of users.

---

## Further Reading

- Meta's "Trend Micro in Content Moderation" (2023)
- YouTube's "Reducing Borderline Content" approach
- NewsGuard's fact-check database (used by multiple platforms)
- Spotify's "Metadata Quality" engineering blog
- Bloomberg Media's "AI-Powered Archive Search" (2022)

