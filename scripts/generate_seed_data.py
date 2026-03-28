#!/usr/bin/env python3
"""Generate seed embeddings for the TurboQuant demo.

Produces a .npz file containing 5,000 diverse sentences and their
OpenAI text-embedding-3-small embeddings. Run once; the output ships
with the project so the demo works without an API key for browsing.

Usage:
    python scripts/generate_seed_data.py --api-key sk-...
    # or
    OPENAI_API_KEY=sk-... python scripts/generate_seed_data.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import openai

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 2048
OUTPUT_NPZ = Path(__file__).resolve().parent.parent / "data" / "seed_embeddings.npz"
OUTPUT_JSON = Path(__file__).resolve().parent.parent / "seed_data.json"


# ---------------------------------------------------------------------------
# Synthetic corpus generation — 15+ domains, ~5000 unique sentences
# ---------------------------------------------------------------------------

DOMAINS: dict[str, list[str]] = {
    "artificial_intelligence": [
        "Deep learning models use multiple layers of neural networks to learn hierarchical representations of data.",
        "Natural language processing enables machines to understand, interpret, and generate human language text.",
        "Computer vision algorithms can identify objects, faces, and scenes in images with superhuman accuracy.",
        "Generative adversarial networks consist of two competing neural networks that produce realistic synthetic data.",
        "Transfer learning allows pre-trained models to be fine-tuned on new tasks with limited labeled data.",
        "Attention mechanisms in transformers weigh the importance of different input elements for each output element.",
        "Large language models are trained on billions of tokens and exhibit emergent capabilities at sufficient scale.",
        "Diffusion models generate high-quality images by iteratively denoising random Gaussian noise.",
        "Multi-modal AI systems process and reason across text, images, audio, and video simultaneously.",
        "Explainable AI techniques help humans understand why a model made a particular prediction or decision.",
        "Neural architecture search automates the design of optimal neural network topologies for specific tasks.",
        "Self-supervised learning extracts useful representations from unlabeled data through pretext tasks.",
        "Knowledge distillation compresses large teacher models into smaller student models while preserving performance.",
        "Prompt engineering crafts input instructions that guide large language models toward desired outputs.",
        "Mixture of experts models route different inputs to specialized sub-networks for efficient computation.",
        "Constitutional AI uses a set of principles to guide and constrain language model behavior.",
        "Chain-of-thought prompting encourages models to break down complex reasoning into intermediate steps.",
        "Sparse attention patterns reduce the quadratic complexity of transformers to linear or near-linear scaling.",
        "Reinforcement learning from human feedback aligns language model outputs with human preferences.",
        "Retrieval-augmented generation combines parametric knowledge with external document retrieval.",
        "Vision transformers apply the transformer architecture directly to sequences of image patches.",
        "Contrastive learning trains representations by pulling similar examples together and pushing dissimilar ones apart.",
        "Quantization reduces neural network precision from 32-bit to 8-bit or lower to improve inference speed.",
        "Pruning removes unnecessary weights from neural networks to create smaller and faster models.",
        "Few-shot learning enables models to generalize from just a handful of labeled examples.",
    ],
    "quantum_computing": [
        "Quantum bits or qubits can exist in superposition, representing both zero and one simultaneously.",
        "Quantum entanglement creates correlations between particles that persist regardless of physical distance.",
        "Shor's algorithm can factor large numbers exponentially faster than any known classical algorithm.",
        "Grover's algorithm provides a quadratic speedup for searching unsorted databases using quantum mechanics.",
        "Quantum error correction encodes logical qubits across multiple physical qubits to protect against noise.",
        "Superconducting qubits operate at temperatures near absolute zero inside dilution refrigerators.",
        "Trapped ion quantum computers use electromagnetic fields to confine and manipulate individual charged atoms.",
        "Quantum annealing solves optimization problems by finding the lowest energy state of a quantum system.",
        "Topological quantum computing uses exotic particles called anyons to create inherently error-resistant qubits.",
        "Quantum key distribution guarantees secure communication based on the fundamental laws of quantum physics.",
        "Variational quantum eigensolvers estimate molecular ground-state energies using hybrid classical-quantum algorithms.",
        "Quantum machine learning explores potential advantages of quantum processors for training models.",
        "Quantum supremacy refers to a quantum computer solving a problem intractable for any classical computer.",
        "Decoherence is the primary challenge in quantum computing as qubits lose their quantum properties rapidly.",
        "Photonic quantum computers use photons of light as qubits and operate at room temperature.",
    ],
    "biology_medicine": [
        "CRISPR-Cas9 enables precise gene editing by cutting DNA at specific locations guided by RNA sequences.",
        "Protein folding determines the three-dimensional structure and function of biological molecules.",
        "AlphaFold predicted the structure of over 200 million proteins using deep learning techniques.",
        "mRNA vaccines instruct cells to produce viral proteins that trigger protective immune responses.",
        "Immunotherapy harnesses the body's own immune system to recognize and destroy cancer cells.",
        "Single-cell RNA sequencing reveals gene expression patterns in individual cells within complex tissues.",
        "Microbiome research studies the trillions of microorganisms that inhabit the human body and affect health.",
        "Organoids are miniature lab-grown organs that model human development and disease in three dimensions.",
        "Gene therapy replaces or repairs defective genes to treat inherited diseases at their molecular root.",
        "Synthetic biology designs and constructs new biological parts, devices, and systems for useful purposes.",
        "Liquid biopsies detect cancer-derived DNA fragments circulating in the bloodstream without invasive surgery.",
        "Optogenetics uses light to control genetically modified neurons with millisecond precision.",
        "Epigenetics studies heritable changes in gene expression that occur without altering the DNA sequence itself.",
        "CAR-T cell therapy engineers patients' own immune cells to recognize and attack specific cancer targets.",
        "Nanomedicine uses nanoparticles to deliver drugs directly to diseased cells while sparing healthy tissue.",
        "Antibody-drug conjugates combine the targeting precision of antibodies with the potency of cytotoxic drugs.",
        "Xenotransplantation explores using genetically modified animal organs for human transplant recipients.",
        "Brain-computer interfaces translate neural signals into commands that control external devices or prosthetics.",
        "Spatial transcriptomics maps gene expression patterns while preserving tissue architecture and cellular context.",
        "Phage therapy uses bacteriophage viruses to treat antibiotic-resistant bacterial infections.",
    ],
    "space_astronomy": [
        "The James Webb Space Telescope observes infrared light from the universe's earliest galaxies.",
        "Black holes warp spacetime so severely that nothing, not even light, can escape their gravitational pull.",
        "Mars rovers analyze soil composition and search for signs of ancient microbial life on the red planet.",
        "Gravitational wave detectors measure ripples in spacetime caused by merging black holes and neutron stars.",
        "Exoplanet detection methods include transit photometry and radial velocity wobble of host stars.",
        "Dark matter makes up roughly 27 percent of the universe but does not interact with electromagnetic radiation.",
        "Dark energy drives the accelerating expansion of the universe and constitutes about 68 percent of its energy.",
        "Asteroid mining could provide rare earth metals and water for deep space missions and lunar colonies.",
        "Solar sails use radiation pressure from sunlight to propel spacecraft without consuming fuel.",
        "The cosmic microwave background radiation is the afterglow of the Big Bang observed across the entire sky.",
        "Pulsars are rapidly rotating neutron stars that emit beams of electromagnetic radiation like cosmic lighthouses.",
        "The Hubble constant measures the rate at which the universe is expanding and remains a topic of active research.",
        "Space debris threatens orbital infrastructure and requires active removal strategies for long-term sustainability.",
        "Starship is designed as a fully reusable launch vehicle capable of carrying over 100 tons to low Earth orbit.",
        "Ion propulsion engines produce very low thrust but can operate for years, enabling deep space exploration.",
    ],
    "climate_environment": [
        "Carbon capture technologies extract carbon dioxide from industrial emissions and the ambient atmosphere.",
        "Renewable energy sources like solar and wind now generate electricity cheaper than fossil fuels in many regions.",
        "Ocean acidification threatens coral reefs and marine ecosystems as seawater absorbs excess atmospheric CO2.",
        "Permafrost thawing releases methane and CO2 stored in frozen organic matter, creating a feedback loop.",
        "Urban heat islands raise city temperatures several degrees above surrounding rural areas due to built surfaces.",
        "Desalination plants convert seawater into fresh water using reverse osmosis membrane filtration.",
        "Biodiversity loss accelerates as habitat destruction, pollution, and climate change threaten global ecosystems.",
        "Circular economy principles minimize waste by designing products for reuse, repair, and recycling.",
        "Precision agriculture uses sensors, GPS, and data analytics to optimize crop yields while reducing resource usage.",
        "Green hydrogen produced via electrolysis using renewable electricity could decarbonize heavy industry.",
        "Mangrove forests sequester carbon at rates up to four times greater than tropical rainforests per hectare.",
        "Electric vehicle adoption reduces transportation emissions but requires sustainable battery supply chains.",
        "Climate models simulate interactions between the atmosphere, oceans, land surface, and ice sheets.",
        "Wildfire seasons are growing longer and more intense due to rising temperatures and prolonged drought.",
        "Methane emissions from livestock and rice paddies contribute significantly to agricultural greenhouse gases.",
    ],
    "materials_engineering": [
        "Graphene is a single layer of carbon atoms arranged in a hexagonal lattice with extraordinary strength.",
        "Metamaterials are engineered structures with properties not found in nature, enabling invisibility cloaking.",
        "Solid-state batteries replace liquid electrolytes with solid materials for safer and denser energy storage.",
        "3D printing builds complex geometries layer by layer from metals, polymers, ceramics, and biological materials.",
        "Shape memory alloys return to their original form after deformation when heated above a transition temperature.",
        "Self-healing materials autonomously repair cracks and damage without external intervention.",
        "Aerogels are ultralight porous materials with exceptional thermal insulation and sound absorption properties.",
        "Perovskite solar cells achieve high efficiency at low manufacturing cost but face stability challenges.",
        "Carbon fiber composites combine extremely high strength with low weight for aerospace and automotive applications.",
        "Biodegradable plastics derived from plant starches decompose naturally, reducing persistent plastic pollution.",
        "Quantum dots are semiconductor nanocrystals that emit pure, tunable colors for displays and biological imaging.",
        "Thermoelectric materials convert temperature differences directly into electrical voltage for waste heat recovery.",
        "High-entropy alloys contain five or more principal elements in near-equal proportions with unique properties.",
        "Metal-organic frameworks have enormous internal surface areas ideal for gas storage and molecular separation.",
        "Piezoelectric materials generate electric charge in response to mechanical stress for sensors and energy harvesting.",
    ],
    "cybersecurity_privacy": [
        "Zero-trust architecture requires continuous verification of every user and device accessing network resources.",
        "Homomorphic encryption allows computations on encrypted data without ever decrypting it.",
        "Ransomware attacks encrypt victims' files and demand cryptocurrency payments for decryption keys.",
        "Multi-factor authentication combines passwords with biometrics or hardware tokens to prevent unauthorized access.",
        "Differential privacy adds calibrated mathematical noise to query results to protect individual data records.",
        "Supply chain attacks compromise software dependencies to infiltrate thousands of downstream organizations.",
        "Post-quantum cryptography develops encryption algorithms resistant to attacks by future quantum computers.",
        "Bug bounty programs reward security researchers for responsibly disclosing software vulnerabilities.",
        "Secure enclaves provide hardware-isolated execution environments that protect sensitive computations.",
        "Federated learning trains models across distributed devices without centralizing raw user data.",
        "Adversarial machine learning studies attacks that fool AI models through carefully crafted input perturbations.",
        "Blockchain provides a tamper-resistant distributed ledger for recording transactions without central authority.",
        "Digital forensics analyzes electronic evidence to investigate cybercrimes and data breach incidents.",
        "Software supply chain integrity verification ensures packages haven't been tampered with before deployment.",
        "Secure multi-party computation enables joint analysis of private datasets without revealing individual inputs.",
    ],
    "robotics_automation": [
        "Collaborative robots work safely alongside humans in manufacturing environments without physical barriers.",
        "Simultaneous localization and mapping allows robots to build environment maps while tracking their own position.",
        "Soft robotics uses flexible materials inspired by biological organisms for delicate manipulation tasks.",
        "Swarm robotics coordinates large numbers of simple robots to accomplish complex tasks through emergent behavior.",
        "Autonomous drones inspect bridges, power lines, and pipelines in locations too dangerous for human workers.",
        "Surgical robots enable minimally invasive procedures with enhanced precision and reduced patient recovery time.",
        "Warehouse automation uses mobile robots to pick, sort, and transport goods in fulfillment centers.",
        "Legged robots traverse uneven terrain that wheeled vehicles cannot navigate in disaster response scenarios.",
        "Robotic process automation mimics human interactions with software to automate repetitive business workflows.",
        "Haptic feedback systems let robot operators feel forces and textures when controlling remote manipulators.",
        "Agricultural robots automate harvesting, weeding, and crop monitoring to address labor shortages in farming.",
        "Underwater autonomous vehicles survey ocean floors, inspect subsea infrastructure, and collect environmental data.",
        "Exoskeletons augment human strength and endurance for rehabilitation, industrial lifting, and military applications.",
        "Digital twin simulations allow engineers to test and optimize robot behaviors before deploying them physically.",
        "Reinforcement learning enables robots to acquire complex motor skills through trial and error in simulation.",
    ],
    "economics_finance": [
        "Algorithmic trading uses mathematical models to execute financial transactions at speeds beyond human capability.",
        "Decentralized finance eliminates intermediaries by providing financial services through blockchain smart contracts.",
        "Central bank digital currencies are government-issued digital money designed as electronic equivalents of cash.",
        "Quantitative easing injects liquidity into financial markets by purchasing government bonds and securities.",
        "Credit scoring models use machine learning to assess borrower risk from thousands of data points.",
        "High-frequency trading firms compete on microsecond latency to capture fleeting market arbitrage opportunities.",
        "Sustainable investing integrates environmental, social, and governance factors into portfolio construction decisions.",
        "Stablecoins maintain a fixed value by pegging to fiat currencies or using algorithmic supply adjustment.",
        "Microfinance provides small loans and financial services to entrepreneurs in developing economies.",
        "Inflation targeting is a monetary policy strategy where central banks aim for a specific annual price increase.",
        "Supply chain financing optimizes working capital by enabling early payment of invoices at a discount.",
        "Real-time gross settlement systems process large-value interbank payments instantly and irrevocably.",
        "Insurtech companies use AI and telematics to personalize insurance pricing and streamline claims processing.",
        "Tokenized real estate divides property ownership into blockchain tokens accessible to small investors.",
        "Natural language processing extracts financial sentiment from news articles and earnings call transcripts.",
    ],
    "history": [
        "The printing press invented by Gutenberg around 1440 democratized knowledge and fueled the Renaissance.",
        "The Industrial Revolution transformed societies from agrarian economies to urban manufacturing centers.",
        "Ancient Egyptian engineers built the Great Pyramid of Giza using over two million limestone blocks.",
        "The Roman aqueduct system transported water across vast distances using gravity and precise engineering.",
        "The Silk Road facilitated trade and cultural exchange between East Asia, the Middle East, and Europe.",
        "The Renaissance period saw a flourishing of art, science, and philosophy across European city-states.",
        "The French Revolution abolished feudal privileges and established principles of citizenship and rights.",
        "The discovery of penicillin by Alexander Fleming in 1928 launched the era of antibiotic medicine.",
        "The Apollo 11 mission in 1969 achieved the first crewed Moon landing in human history.",
        "The Rosetta Stone provided the key to deciphering Egyptian hieroglyphs through its trilingual inscription.",
        "The Magna Carta signed in 1215 established the principle that everyone, including the king, is subject to law.",
        "The Library of Alexandria was the ancient world's greatest repository of knowledge and scholarship.",
        "The construction of the Panama Canal connected the Atlantic and Pacific Oceans through a 50-mile waterway.",
        "The invention of the telegraph in the 1830s enabled near-instantaneous long-distance communication.",
        "The Green Revolution of the 1960s dramatically increased agricultural production through high-yield crop varieties.",
    ],
    "philosophy_psychology": [
        "Cognitive behavioral therapy identifies and restructures negative thought patterns to treat mental health disorders.",
        "The trolley problem illustrates moral dilemmas between utilitarian outcomes and deontological principles.",
        "Flow state describes the psychological condition of complete immersion and focus during challenging activities.",
        "Confirmation bias leads people to favor information that supports their existing beliefs while ignoring contradictions.",
        "The Turing test evaluates whether a machine can exhibit intelligent behavior indistinguishable from a human.",
        "Existentialism emphasizes individual freedom, choice, and the responsibility that accompanies human existence.",
        "The bystander effect shows that individuals are less likely to help in emergencies when others are present.",
        "Neuroplasticity describes the brain's ability to reorganize neural pathways throughout a person's lifetime.",
        "Mindfulness meditation reduces stress and improves attention by training focused awareness of the present moment.",
        "The Dunning-Kruger effect describes how people with limited knowledge overestimate their own competence.",
        "Stoic philosophy teaches resilience through accepting what cannot be controlled and focusing on virtuous action.",
        "Attachment theory describes how early childhood bonds with caregivers shape adult relationship patterns.",
        "The prisoner's dilemma demonstrates how rational self-interest can lead to collectively suboptimal outcomes.",
        "Positive psychology studies the conditions and practices that contribute to human flourishing and well-being.",
        "The mere exposure effect shows that repeated exposure to a stimulus increases preference for it.",
    ],
    "sports_fitness": [
        "High-intensity interval training alternates short bursts of vigorous exercise with recovery periods.",
        "Biomechanical analysis uses motion capture technology to optimize athletic technique and prevent injuries.",
        "Sports analytics leverages data science to evaluate player performance and inform strategic decisions.",
        "Altitude training stimulates red blood cell production to enhance oxygen delivery during competition.",
        "Periodization structures training into phases to peak athletic performance for specific competition dates.",
        "Wearable fitness trackers monitor heart rate, sleep quality, and activity levels throughout the day.",
        "Cryotherapy exposes the body to extreme cold temperatures to reduce inflammation and accelerate recovery.",
        "Plyometric exercises develop explosive power through rapid stretching and contraction of muscle groups.",
        "Mental performance coaching builds psychological skills like visualization, focus, and competitive mindset.",
        "Recovery nutrition timing optimizes protein and carbohydrate intake within windows after intense exercise.",
        "Video assistant referee technology reviews critical match decisions using multiple camera angles.",
        "Swim stroke analysis uses underwater cameras and sensors to minimize drag and maximize propulsion.",
        "Functional movement screening identifies mobility limitations and injury risk before beginning training programs.",
        "Anti-doping agencies use biological passport systems to detect performance-enhancing drug use over time.",
        "Virtual reality training simulates game scenarios so athletes can practice decision-making without physical fatigue.",
    ],
    "music_arts": [
        "Algorithmic composition uses mathematical rules and randomness to generate musical pieces autonomously.",
        "Digital audio workstations enable professional music production using software synthesizers and effects.",
        "Generative art uses algorithms, AI, and procedural rules to create visual artworks autonomously.",
        "Spatial audio technology creates immersive three-dimensional soundscapes using object-based rendering.",
        "Motion capture technology translates performers' movements into digital animations for film and games.",
        "Procedural generation creates vast virtual worlds and game content using mathematical algorithms.",
        "Neural style transfer applies the visual characteristics of one artwork to another image using deep learning.",
        "Acoustic engineering designs concert halls and recording studios for optimal sound quality and distribution.",
        "Music information retrieval extracts features like tempo, key, and mood from audio recordings computationally.",
        "Interactive installations combine sensors, projections, and sound to create responsive art experiences.",
        "Additive manufacturing enables sculptors to create complex geometric forms impossible with traditional techniques.",
        "Real-time ray tracing renders photorealistic lighting, shadows, and reflections in interactive 3D graphics.",
        "Haptic musical instruments provide tactile feedback to performers playing digital synthesizers.",
        "Computational photography merges multiple exposures and AI processing to enhance image quality.",
        "Volumetric video captures performers from all angles, enabling viewers to explore scenes in three dimensions.",
    ],
    "food_agriculture": [
        "Vertical farming grows crops in stacked indoor layers using LED lighting and hydroponic nutrient solutions.",
        "Precision fermentation programs microorganisms to produce specific proteins, fats, and flavors for food.",
        "Plant-based meat alternatives replicate the taste and texture of animal products using vegetable proteins.",
        "Aquaponics combines fish farming with hydroponic plant cultivation in a symbiotic closed-loop system.",
        "Food traceability systems use blockchain to track ingredients from farm to table for safety transparency.",
        "Cultured meat grows real animal tissue from stem cells without raising or slaughtering livestock.",
        "Soil microbiome management enhances crop productivity by cultivating beneficial bacterial and fungal communities.",
        "Drone-based crop monitoring uses multispectral imaging to detect plant stress, disease, and nutrient deficiency.",
        "Gene editing develops crop varieties resistant to drought, pests, and disease without transgenic modifications.",
        "Cold plasma treatment sanitizes food surfaces and extends shelf life without chemical preservatives.",
        "Controlled environment agriculture regulates temperature, humidity, and CO2 to maximize year-round crop yields.",
        "Insect farming produces high-protein animal feed with a fraction of the land and water used by traditional livestock.",
        "Food waste reduction technologies convert agricultural byproducts into valuable materials and energy.",
        "Robotic harvesting systems use computer vision to selectively pick ripe fruits and vegetables.",
        "Nutrigenomics studies how individual genetic variation affects dietary requirements and food metabolism.",
    ],
    "architecture_urban": [
        "Parametric design uses algorithms to generate complex building geometries optimized for structural performance.",
        "Passive house standards achieve ultra-low energy consumption through insulation, ventilation, and airtightness.",
        "Biomimetic architecture draws inspiration from natural structures to create efficient and resilient buildings.",
        "Smart cities integrate sensors, data analytics, and connected infrastructure to improve urban quality of life.",
        "Mass timber construction uses engineered wood products as a sustainable alternative to steel and concrete.",
        "Green roofs and walls provide insulation, manage stormwater, and support urban biodiversity.",
        "Modular construction prefabricates building components in factories for rapid on-site assembly.",
        "Digital twin technology creates real-time virtual models of buildings for facilities management and optimization.",
        "Adaptive reuse converts abandoned industrial buildings into housing, offices, and cultural spaces.",
        "Transit-oriented development concentrates housing and commerce around public transportation stations.",
        "Earthquake-resistant design uses base isolation and energy dissipation to protect structures from seismic forces.",
        "Net-zero energy buildings generate as much renewable energy as they consume over the course of a year.",
        "Urban farming integrates food production into city landscapes through rooftop gardens and community plots.",
        "Building information modeling creates intelligent 3D models that coordinate architecture, structure, and systems.",
        "Responsive building facades adjust shading, ventilation, and daylight based on weather and occupancy sensors.",
    ],
    "law_governance": [
        "Algorithmic auditing evaluates automated decision systems for bias, fairness, and regulatory compliance.",
        "Data sovereignty laws require personal information to be stored and processed within national borders.",
        "Intellectual property frameworks struggle to address ownership of AI-generated creative works and inventions.",
        "Regulatory sandboxes allow fintech companies to test innovative services under relaxed compliance requirements.",
        "Digital identity systems use biometrics and cryptography to verify individuals across government services.",
        "Antitrust enforcement examines whether technology platform mergers reduce competition and harm consumers.",
        "Environmental impact assessments evaluate proposed developments for ecological and community consequences.",
        "Open government data initiatives publish public datasets to promote transparency and civic innovation.",
        "International humanitarian law establishes rules of armed conflict protecting civilians and combatants.",
        "Restorative justice focuses on repairing harm through dialogue between victims, offenders, and communities.",
        "Freedom of information legislation grants citizens the right to access documents held by public authorities.",
        "Cybercrime legislation criminalizes unauthorized computer access, data theft, and online fraud.",
        "Proportional representation electoral systems allocate legislative seats based on each party's vote share.",
        "Treaty law governs binding agreements between sovereign nations on trade, security, and human rights.",
        "Administrative law provides judicial review of government agency decisions to ensure procedural fairness.",
    ],
    "transportation_logistics": [
        "Autonomous vehicles use sensor fusion combining LiDAR, cameras, and radar for real-time environmental perception.",
        "Hyperloop transport systems propel passenger pods through low-pressure tubes at near-aircraft speeds.",
        "Electric vertical takeoff and landing aircraft promise urban air mobility for short-distance passenger trips.",
        "Last-mile delivery robots navigate sidewalks autonomously to bring packages directly to customers' doors.",
        "Predictive maintenance algorithms analyze sensor data to schedule vehicle repairs before breakdowns occur.",
        "Route optimization software minimizes fuel consumption and delivery times across complex logistics networks.",
        "Platooning connects trucks in closely spaced convoys using vehicle-to-vehicle communication for fuel efficiency.",
        "Maglev trains levitate above tracks using magnetic forces, eliminating friction for ultra-high-speed travel.",
        "Port automation uses autonomous cranes and guided vehicles to load and unload container ships efficiently.",
        "Mobility as a service platforms integrate public transit, ride-sharing, and micro-mobility into single apps.",
        "Battery swapping stations replace depleted electric vehicle batteries with fully charged ones in minutes.",
        "Cold chain logistics maintains precise temperature control throughout the transport of perishable goods.",
        "Digital freight matching platforms connect shippers with carriers in real time to reduce empty truck miles.",
        "Geofencing technology creates virtual boundaries to manage fleet operations and enforce speed limits.",
        "Intermodal transportation combines rail, truck, and ship to move goods efficiently across long distances.",
    ],
    "education": [
        "Adaptive learning platforms personalize instruction based on individual student performance and learning pace.",
        "Massive open online courses provide university-level education accessible to millions of learners worldwide.",
        "Gamification applies game design elements like points, badges, and leaderboards to increase learning engagement.",
        "Spaced repetition algorithms schedule review sessions at optimal intervals to maximize long-term memory retention.",
        "Project-based learning engages students in solving real-world problems through collaborative investigation.",
        "Learning analytics tracks student behavior and performance data to identify at-risk learners early.",
        "Virtual laboratories simulate scientific experiments that would be too expensive or dangerous for classrooms.",
        "Competency-based education allows students to advance upon demonstrating mastery rather than seat time.",
        "Peer instruction has students explain concepts to each other, deepening understanding through teaching.",
        "Universal design for learning provides multiple means of engagement, representation, and expression.",
        "Formative assessment provides ongoing feedback during the learning process rather than only at the end.",
        "Flipped classrooms assign lecture content as homework and use class time for active problem-solving.",
        "Social-emotional learning develops students' self-awareness, empathy, and relationship management skills.",
        "Open educational resources provide freely accessible teaching materials that reduce barriers to quality education.",
        "Microlearning delivers content in short, focused segments designed for just-in-time skill development.",
    ],
    "energy": [
        "Nuclear fusion aims to replicate the energy production of stars by fusing hydrogen isotopes into helium.",
        "Offshore wind farms harness stronger and more consistent winds at sea using massive turbine installations.",
        "Concentrated solar power uses mirrors to focus sunlight onto receivers that generate heat for electricity.",
        "Grid-scale battery storage systems balance intermittent renewable energy supply with continuous electricity demand.",
        "Small modular reactors provide nuclear power in compact factory-built units for remote or industrial sites.",
        "Geothermal energy extracts heat from deep underground rock formations to generate baseload electricity.",
        "Hydrogen fuel cells convert hydrogen and oxygen into electricity with water as the only byproduct.",
        "Floating solar panels installed on reservoirs generate electricity while reducing water evaporation.",
        "Superconducting power cables transmit electricity with zero resistance, eliminating transmission losses.",
        "Wave energy converters capture the kinetic energy of ocean surface waves to generate renewable electricity.",
        "Vehicle-to-grid technology allows electric cars to sell stored energy back to the power grid during peak demand.",
        "Advanced nuclear fuels like HALEU enable higher efficiency and longer operating cycles in next-generation reactors.",
        "Thermal energy storage heats materials during cheap power periods and releases energy when demand peaks.",
        "Agrivoltaics combines solar panel installations with agricultural crop production on the same land.",
        "Perovskite-silicon tandem solar cells stack two absorber materials to capture more of the solar spectrum.",
    ],
}


def generate_corpus(target_count: int = 5000, seed: int = 42) -> list[str]:
    """Generate a diverse corpus of sentences by expanding domain templates."""
    rng = random.Random(seed)
    sentences: list[str] = []

    # Collect all base sentences
    all_base: list[str] = []
    for domain_sents in DOMAINS.values():
        all_base.extend(domain_sents)

    sentences.extend(all_base)

    # If we need more, create paraphrased variants
    prefixes = [
        "Research shows that ",
        "Recent advances demonstrate that ",
        "Studies indicate that ",
        "Experts agree that ",
        "It is well established that ",
        "Evidence suggests that ",
        "Scientists have found that ",
        "A growing body of work confirms that ",
        "Industry reports show that ",
        "Emerging data reveals that ",
    ]

    suffixes = [
        " This has significant implications for the future.",
        " The impact of this development continues to grow.",
        " This represents a major breakthrough in the field.",
        " Applications of this technology are expanding rapidly.",
        " Further research in this area is actively underway.",
        " This finding has generated considerable interest worldwide.",
        " Practical implementations are already being deployed.",
        " The long-term potential remains substantial.",
        " Cross-disciplinary collaboration is accelerating progress.",
        " Commercial viability is improving year over year.",
    ]

    # Generate variants until we reach target count
    base_pool = list(all_base)
    while len(sentences) < target_count:
        base = rng.choice(base_pool)
        # Lowercase the first char for prefix attachment
        base_lower = base[0].lower() + base[1:]
        # Remove trailing period for suffix attachment
        base_no_period = base.rstrip(".")

        variant_type = rng.randint(0, 2)
        if variant_type == 0:
            variant = rng.choice(prefixes) + base_lower
        elif variant_type == 1:
            variant = base_no_period + "." + rng.choice(suffixes)
        else:
            variant = rng.choice(prefixes) + base_lower.rstrip(".") + "." + rng.choice(suffixes)

        if variant not in sentences:
            sentences.append(variant)

    return sentences[:target_count]


async def embed_corpus(texts: list[str], api_key: str) -> np.ndarray:
    """Embed texts using OpenAI text-embedding-3-small."""
    client = openai.AsyncOpenAI(api_key=api_key)
    all_embeddings: list[list[float]] = []

    total = len(texts)
    for i in range(0, total, BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        print(f"  Embedding batch {i // BATCH_SIZE + 1}/{(total + BATCH_SIZE - 1) // BATCH_SIZE} "
              f"({len(batch)} texts)...")
        response = await client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        sorted_data = sorted(response.data, key=lambda e: e.index)
        all_embeddings.extend([e.embedding for e in sorted_data])

    return np.array(all_embeddings, dtype=np.float32)


async def main():
    parser = argparse.ArgumentParser(description="Generate TurboQuant demo seed embeddings")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""),
                        help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--count", type=int, default=5000, help="Number of sentences to generate")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: Provide --api-key or set OPENAI_API_KEY env var", file=sys.stderr)
        sys.exit(1)

    print(f"Generating {args.count} sentences across {len(DOMAINS)} domains...")
    texts = generate_corpus(args.count)
    print(f"Generated {len(texts)} unique sentences")

    print("Embedding with OpenAI text-embedding-3-small...")
    embeddings = await embed_corpus(texts, args.api_key)
    print(f"Embeddings shape: {embeddings.shape} ({embeddings.nbytes / 1024 / 1024:.1f} MB)")

    # Save as .npz (fast binary format for backend)
    OUTPUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(OUTPUT_NPZ), texts=np.array(texts, dtype=object), embeddings=embeddings)
    npz_size = OUTPUT_NPZ.stat().st_size / 1024 / 1024
    print(f"Saved npz to {OUTPUT_NPZ} ({npz_size:.1f} MB)")

    # Save as JSON in project root (portable, version-controllable)
    json_data = {
        "model": EMBEDDING_MODEL,
        "dim": int(embeddings.shape[1]),
        "count": len(texts),
        "texts": texts,
        "embeddings": embeddings.tolist(),
    }
    OUTPUT_JSON.write_text(json.dumps(json_data), encoding="utf-8")
    json_size = OUTPUT_JSON.stat().st_size / 1024 / 1024
    print(f"Saved json to {OUTPUT_JSON} ({json_size:.1f} MB)")


if __name__ == "__main__":
    asyncio.run(main())
