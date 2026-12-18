"""
Prepare the legal pretraining corpus for Shakti Mini GPT.

Default mode (local CPU / fast):
  Generates a rich, original, 100% legal domain corpus covering tactical
  self-defence awareness, stances, footwork, boxing, Muay Thai, grappling
  escapes, bodyweight & strength training, mobility, breathwork, nutrition,
  hydration, recovery, and strict injury-stop safety principles.

Colab / GPU mode (--stream-open):
  Streams open-licensed English text from Hugging Face (e.g.
  roneneldan/TinyStories or HuggingFaceFW/fineweb-edu) and mixes it with
  the domain corpus so the 25M-30M model learns broad English fluency
  alongside deep tactical martial arts & fitness mastery.
"""

import argparse
import json
from pathlib import Path
from typing import List


DOMAIN_ARTICLES: List[str] = [
    # 1. Situational Awareness & Tactical Self-Defence
    """Situational Awareness and the Foundation of Tactical Self-Defence.
True self-defence begins long before any physical contact occurs. Situational awareness is the disciplined habit of reading your environment without panic or paranoia. When you walk down a street, board a bus, or enter a crowded station, keep your head up, your hands free, and your phone tucked away. Notice exits, lighting, blind corners, and the posture of people around you.
Distance is your greatest ally. An attacker cannot strike or grab you if they cannot close the gap without telegraphing their intent. Maintain an arm-and-a-half reaction buffer whenever an unfamiliar person approaches aggressively. If your instincts signal danger, cross the street, step into a well-lit shop, or move toward a crowd.
De-escalation is not weakness; it is tactical intelligence. Keep your voice calm, firm, and low. Raise your open palms to chest height in a non-threatening fence posture. Open hands look peaceful to witnesses while already positioned to parry a strike or frame against a lunge.
Always prioritize escape over ego. Street violence has no referee, no weight classes, and no guaranteed rules. A hidden weapon or a second assailant can turn a reckless brawl fatal in seconds. The highest victory in real self-defence is returning home uninjured.""",

    # 2. Urban Transit & Environmental Safety
    """Environmental Scanning and Safe Movement in Public Spaces.
Transit stops, stairwells, narrow alleys, and elevated flyovers demand extra discipline. Never rush blindly onto a moving vehicle or step off a bus in the middle of live traffic just because someone urges you to hurry. Wait for a proper stop, check every lane of oncoming traffic, and keep your footing stable.
Carry your bag close to your core with zippers secured and facing your body. Keep one hand free whenever possible so you can catch your balance or create a protective frame if jostled.
When standing on a platform or waiting near a curb, position yourself with a clear line of sight and avoid standing directly on the edge. Your goal is calm readiness: relaxed shoulders, steady breathing, and eyes scanning smoothly rather than staring at a screen.""",

    # 3. Stance, Balance, and Posture
    """The Martial Stance: Structure, Balance, and Chin Protection.
Every effective strike and defensive move starts from the ground up. In a standard orthodox fighting stance, your non-dominant left foot steps forward and your dominant right foot sits slightly back and wider than shoulder-width apart, forming a stable diagonal base. Southpaw fighters mirror this with the right foot forward.
Keep your knees softly bent like loaded springs. Never lock your knees, because locked joints kill your mobility and invite knee injuries. Distribute your weight evenly—roughly fifty-fifty or sixty-forty—so you can shift forward to drive power or glide backward out of range.
Tuck your chin down toward your lead collarbone so your jaw is shielded by your lead shoulder and your raised gloves or hands. Keep your elbows close to your ribs to protect your liver and floating ribs. Your hands sit near cheekbone level, relaxed until the instant of impact. Tension burns stamina; relaxed structure preserves speed.""",

    # 4. Footwork and Angles
    """Footwork Mastery: Moving Without Crossing Your Feet.
Amateurs throw punches with their arms; disciplined fighters move with their feet. The golden rule of martial footwork is simple: never cross your feet and never let them click together. Crossing your feet destroys your base and allows even a light push to knock you down.
To move forward, step first with your lead foot, then slide your rear foot the exact same distance to restore your stance. To move backward, step first with your rear foot, then bring your lead foot back. To move left, lead with the left foot; to move right, lead with the right foot.
Pivoting turns defence into offence. Plant the ball of your lead foot, swing your rear foot around in an arc, and suddenly you have stepped off the opponent's centerline. From an angle, their power hand cannot reach you while your counter lane stands wide open. Practice two-minute rounds of pure shadow footwork before adding punches.""",

    # 5. Boxing Fundamentals: Straight Punches
    """Boxing Fundamentals: The Jab and the Cross.
The jab is the most versatile weapon in boxing. It measures distance, disrupts an opponent's rhythm, defends your centerline, and sets up heavier combinations. Extend your lead hand straight from your chin, rotating the fist slightly at the end so the two large knuckles align with your forearm. Snap it straight back to your cheek along the exact same line—never drop your jab hand after throwing it.
The cross is your primary power punch from the rear hand. Power does not come from arm strength alone; it flows from the kinetic chain. Pivot the ball of your rear foot, turn your rear hip forward, rotate your shoulders, and drive the rear fist straight through the target while your lead hand stays glued to your jaw as a shield. Exhale sharply on every punch to tighten your core and prevent wind-knockout.""",

    # 6. Boxing Fundamentals: Hooks, Uppercuts, and Defence
    """Hooks, Uppercuts, and Defensive Mechanics in Boxing.
The lead hook travels in a compact horizontal arc at close to medium range. Keep your elbow bent near ninety degrees and roughly level with your fist. Rotate your lead foot, hip, and torso as a single unit while keeping your rear hand locked tightly against your chin. Avoid wide swinging haymakers that telegraph your intention and expose your ribs.
The uppercut rises vertically from the legs and hips, not by dropping your hand down to your waist. Dip slightly into your knees, turn your hip upward, and drive the fist through the target with your palm facing you.
Good defence is layered: footwork is your first shield, head movement is your second, and your guard is your third. To slip a straight punch, rotate your torso and move your head just a few inches off the centerline while keeping your eyes fixed on the opponent's chest. To parry, deflect the incoming wrist slightly offline with a small, crisp tap of your palm rather than reaching wildly out of position.""",

    # 7. Muay Thai Fundamentals
    """Muay Thai Mechanics: Teep, Roundhouse Kick, and Clinch Posture.
Muay Thai is the art of eight limbs—fists, elbows, knees, and shins. Its stance is slightly taller and squarer than Western boxing so you can lift either leg instantly to check low kicks.
The teep, or push kick, functions like a jab with the foot. Lift your knee high toward your chest, then thrust your hip forward to drive the ball of your foot straight into the opponent's midsection, pushing them back and breaking their momentum. Retract the knee sharply before setting the foot down.
The Muay Thai roundhouse kick generates force through full hip turnover. Step your standing foot slightly outward at a forty-five-degree angle, pivot on the ball of that foot, swing your kicking hip completely over, and strike with the lower shin rather than the fragile bones of the foot. Swing the same-side arm downward for counterbalance while keeping the opposite hand high on your temple.
To defend a roundhouse kick, execute a shin check: lift your knee straight up toward your elbow with your toes pulled back and shin angled slightly outward to absorb impact on the thick bone.""",

    # 8. Grappling and Self-Defence Escapes
    """Grappling Fundamentals: Base, Frames, Sprawl, and Technical Stand-Up.
Even if you prefer striking, you must know how to stay upright and how to get back to your feet if dragged down. Against a wrist grab, do not pull straight back against the stronger muscles of the attacker's arm. Instead, rotate your wrist toward the weakest gap of their grip—the point where their thumb meets their fingers—step in slightly to break their leverage, and snap your hand free toward your shoulder.
To stop a tackle or takedown attempt, sprawl immediately: shoot your hips backward and downward, drop your weight onto the attacker's upper back and shoulders, keep your head up, and widen your legs for heavy base.
If you ever fall to the ground, master the technical stand-up. Sit on one hip with your rear hand posted behind you on the floor, your opposite foot planted flat, and your front arm raised in front of your face as a protective shield. Drive through your posted hand and planted foot to lift your hips, sweep your bottom leg cleanly behind you, and rise straight back into a balanced fighting stance without ever dropping your guard.""",

    # 9. Bodyweight Strength Foundations
    """Bodyweight Strength Training: Mastering Your Own Mass.
Before chasing heavy iron, command your own bodyweight with crisp, controlled form. Push-ups build chest, shoulders, triceps, and anterior core stability. Place hands slightly wider than shoulder-width, keep your body in a straight rigid plank from head to heels, lower your chest close to the floor with elbows angled roughly forty-five degrees from your ribs, and press smoothly back up without letting your hips sag.
Bodyweight squats develop explosive leg power for stances, kicks, and takedown defence. Stand shoulder-width apart with toes turned slightly out, brace your core, push your hips back and down until your thighs are parallel to the floor, keep your knees tracking over your toes, and drive up through your mid-foot and heels.
Pull-ups and inverted rows balance pushing work by strengthening the upper back, lats, and grip. Pair every pushing exercise with a pulling exercise to protect shoulder posture and prevent rotator cuff impingement. Track reps and progress gradually—adding one clean rep or slowing your lowering tempo builds real strength safely.""",

    # 10. Core Conditioning and Stability
    """Tactical Core Training: Anti-Rotation and Trunk Bracing.
A martial artist's core is not built for mirror abs alone; it is the transmission bridge that transfers force from the floor into every punch, kick, and defensive frame. Train all four core functions: anti-extension, anti-rotation, lateral stability, and controlled flexion.
Forearm planks and hollow body holds teach your spine to resist arching under load. Squeeze your glutes, pull your ribs gently down toward your pelvis, and breathe steadily rather than holding your breath. Side planks fortify the obliques and lateral hip stabilizers, protecting your balance during kicks and scrambles.
Dead bugs and bird dogs build deep cross-body coordination while keeping the lower back completely safe. Quality beats quantity: thirty seconds of fully braced, shaking tension in a clean plank beats three minutes of sagging hips.""",

    # 11. Mobility, Warm-Up, and Joint Longevity
    """Warm-Up Protocols and Mobility for Injury-Free Training.
Never launch into explosive kicks, sprints, or heavy sets with cold muscles and stiff joints. Spend five to eight minutes on a dynamic warm-up before every session. Start with light marching or gentle jump-rope rhythm to raise core temperature, then mobilize each major joint: neck nods, shoulder circles, arm swings, thoracic spine twists, hip circles, leg swings, and ankle rolls.
Save long static stretches—holding a hamstring or hip-flexor stretch for thirty to sixty seconds—for your cool-down after training when tissues are warm and pliable.
Joint longevity is a strategic asset. Spend two minutes on wrist warm-ups before push-ups or bag work, and strengthen your ankles with slow calf raises and single-leg balance holds. A fighter who trains consistently for five years without injury surpasses the reckless athlete who burns out in two months.""",

    # 12. Breathwork and Asthma-Aware Conditioning
    """Breathwork, Pacing, and Safe Conditioning for Respiratory Health.
Controlled breathing regulates heart rate, sharpens focus, and extends combat endurance. Practice diaphragmatic nasal breathing during rest and low-intensity movement: inhale smoothly through the nose for four seconds so your belly expands, and exhale slowly for six seconds to calm the nervous system.
During strikes or heavy exertion, use a crisp, short exhale through pursed lips or teeth. Never hold your breath throughout an entire combination or plank, because breath-holding spikes blood pressure and triggers early fatigue.
If you live with asthma or sensitive airways, train smart: warm up gradually rather than sprinting cold, keep your prescribed controller inhaler routine consistent, avoid polluted or smoke-filled rooms, and stop immediately if you feel chest tightness, wheezing, or unusual shortness of breath. True strength respects medical reality.""",

    # 13. Nutrition, Hydration, and Zero-Sugar Discipline
    """Fueling the Body: Protein, Hydration, and Smart Clean Eating.
Training breaks muscle fibers down; nutrition and sleep rebuild them stronger. Aim for a reliable protein source at every major meal—eggs, dal, paneer, curd, chicken, fish, roasted chana, or soya—paired with whole grains, seasonal vegetables, and healthy fats from nuts and seeds.
Hydration governs cognitive sharpness, joint lubrication, and muscular endurance. Drink plain room-temperature water consistently throughout the day instead of waiting until you feel parched. When sweating heavily outdoors in humid weather, replenish electrolytes sensibly—for example, plain water paired with a moderate-sodium spiced buttermilk or an oral rehydration solution—while avoiding ice-cold sugary street sodas that irritate the throat and spike blood sugar without real nourishment.
Cutting refined sugar and deep-fried street snacks stabilizes your daily energy, reduces gut inflammation, and keeps your reflexes sharp. Carry simple, shelf-stable whole snacks like roasted chana, peanuts, makhana, or a clean low-sugar protein bar when traveling so hunger never forces you into junk food traps.""",

    # 14. Sleep and Recovery Science
    """Sleep, Nervous System Recovery, and Progressive Discipline.
Muscles do not grow during the workout; they grow during deep sleep. Consistently getting seven to eight hours of quality sleep repairs muscle tissue, consolidates motor skills learned in martial arts drills, balances hormones, and sharpens emotional control.
Build a simple evening wind-down: dim screens thirty minutes before bed, finish heavy meals at least two hours before lying down, hydrate lightly, and keep a consistent sleep window such as ten-thirty at night to five-thirty in the morning.
Schedule at least one to two active recovery days each week—light walking, gentle stretching, and mobility flow. Overtraining shows up as lingering soreness, irritability, elevated resting heart rate, and sloppy technique. Rest is part of the training plan, not a betrayal of it.""",

    # 15. Strict Injury-Stop Rules and Training Ethics
    """Injury-Stop Rules: Distinguishing Productive Effort from Harm.
Every disciplined athlete must know the exact line between healthy effort and dangerous pain. Normal muscle burn, steady fatigue, and mild next-day soreness are expected parts of conditioning. Sharp, stabbing, pinching, or radiating pain inside a joint—knees, lower back, shoulders, wrists, or neck—is an immediate stop signal.
Stop any drill or workout at once if you experience chest pain, dizziness, lightheadedness, blurred vision, numbness, tingling, wheezing, or sudden joint instability. Do not try to push through a sharp pop or grind. Ice or rest as appropriate, inspect your form only after healing, and consult a qualified doctor if symptoms persist.
Never spar hard without proper protective gear, supervision, and mutual control. Ego-driven brawling damages brains and joints while teaching bad habits. Train with calm precision, protect your body as your lifelong weapon, and build strength that lasts decades.""",

    # 16. Shadowboxing & Solo Home Training Blueprint
    """Solo Home Training: Building Real Skill Without a Gym.
You do not need an expensive gym to forge lethal fundamentals and athletic conditioning. Clear a small two-meter space at home and structure a disciplined thirty-minute session: five minutes of dynamic warm-up, three three-minute rounds of focused shadowboxing with one minute of rest between rounds, ten minutes of bodyweight strength circuits, and five minutes of stretching and nasal recovery breathing.
During shadowboxing, visualize a real opponent of your own height. Round one focuses purely on footwork, guard discipline, and snapping crisp jabs. Round two adds two- and three-punch combinations followed immediately by a slip or pivot out. Round three weaves in defensive checks, sprawls, and controlled teep kicks. Film yourself occasionally to spot dropped hands or crossed feet.""",

    # 17. Mental Fortitude and Tactical Calm
    """Mental Fortitude: Composure Under Pressure.
Fear is a natural biological alarm, not a flaw. Under sudden stress, adrenaline floods the bloodstream, raising heart rate and narrowing vision into tunnel sight. The untrained mind freezes or lashes out blindly; the trained mind breathes, widens its gaze, and executes simple gross-motor fundamentals.
Practice tactical breathing when stressed: inhale for four seconds, hold gently for two, exhale slowly for six. This activates the parasympathetic brake and restores clear judgment.
Confidence does not come from loud boasting; it comes from kept promises—showing up for your morning drills, eating clean, protecting your sleep, and mastering the basics until they become automatic.""",

    # 18. Beginner 4-Week Tactical Fitness Progression
    """Structured Four-Week Progression for Beginners.
Week one establishes consistency and clean technique: three twenty-minute sessions of stance, basic footwork, wall or incline push-ups, bodyweight squats, and short planks. Focus entirely on alignment and breathing.
Week two adds volume gently: three twenty-five-minute sessions introducing the jab-cross combination, glute bridges, inverted rows or towel rows, and dead bugs.
Week three introduces light interval conditioning: three thirty-minute sessions combining shadowboxing rounds with controlled bodyweight circuits and hip mobility flow.
Week four consolidates form and tests endurance: increase plank holds by ten seconds, add two clean reps per strength set, and review every defensive habit—chin tucked, elbows in, eyes forward, and feet never crossed."""
]


def build_domain_corpus(repeat_factor: int = 12) -> str:
    """Assemble clean domain corpus with natural document separators."""
    blocks: List[str] = []
    # Include multiple structured variations / study summaries so pretraining gets rich signal
    for _ in range(repeat_factor):
        for article in DOMAIN_ARTICLES:
            blocks.append(article.strip())
    return "\n\n<|eos|>\n\n".join(blocks) + "\n\n<|eos|>\n"


def stream_open_corpus(dataset_name: str, max_docs: int) -> List[str]:
    """Stream legal open-licensed English text via Hugging Face datasets (Colab GPU mode)."""
    from datasets import load_dataset  # type: ignore

    print(f"[Pretrain Data] Streaming up to {max_docs} docs from {dataset_name}...")
    if dataset_name == "roneneldan/TinyStories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        text_key = "text"
    else:
        ds = load_dataset(dataset_name, split="train", streaming=True)
        text_key = "text"

    docs: List[str] = []
    for i, row in enumerate(ds):
        if i >= max_docs:
            break
        txt = (row.get(text_key) or "").strip()
        if len(txt) >= 80:
            docs.append(txt)
    print(f"[Pretrain Data] Collected {len(docs)} open-licensed documents.")
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare legal pretraining corpus for Shakti Mini GPT.")
    parser.add_argument("--output", default="data/pretrain_corpus.txt", help="Output text corpus path.")
    parser.add_argument("--repeat-domain", type=int, default=12, help="Domain corpus repeat factor.")
    parser.add_argument(
        "--stream-open",
        action="store_true",
        help="Also stream legal open-licensed English text from Hugging Face (recommended on Colab GPU).",
    )
    parser.add_argument(
        "--open-dataset",
        default="roneneldan/TinyStories",
        help="Open-licensed HF dataset to stream when --stream-open is set.",
    )
    parser.add_argument(
        "--max-open-docs",
        type=int,
        default=15000,
        help="Maximum open-licensed documents to stream when --stream-open is set.",
    )
    parser.add_argument(
        "--include-sft",
        default="data/sft_goddess.jsonl",
        help="Optional SFT JSONL to also blend domain knowledge lightly.",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parts: List[str] = [build_domain_corpus(repeat_factor=args.repeat_domain)]

    if args.stream_open:
        open_docs = stream_open_corpus(args.open_dataset, args.max_open_docs)
        parts.append("\n\n<|eos|>\n\n".join(open_docs) + "\n\n<|eos|>\n")

    sft_path = Path(args.include_sft)
    if sft_path.exists():
        sft_blocks: List[str] = []
        for line in sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sft_blocks.append(f"Question: {row['prompt']}\nGuidance: {row['response']}")
        if sft_blocks:
            parts.append("\n\n<|eos|>\n\n".join(sft_blocks) + "\n\n<|eos|>\n")

    full_text = "\n".join(parts)
    out_path.write_text(full_text, encoding="utf-8")
    print(
        f"[Pretrain Data] Wrote {out_path} | {len(full_text):,} chars | "
        f"{len(full_text.split()):,} words"
    )


if __name__ == "__main__":
    main()
