HERO = ("a battle-hardened ancient warrior with long black hair tied back, a short dark beard, crimson war paint across his eyes, "
        "wearing ornate bronze and leather armor and a dark red cloak")
ELDER = "an old one-eyed war chief with a grey braided beard, fur mantle and iron shoulder plates"
WOMAN = "a young woman with braided auburn hair wearing a rough wool tunic and a green shawl"
WARLORD = "a towering pale warlord with a scarred face, black horned helmet, black iron armor and a heavy curved greatsword"
STYLE = ("epic historical war film, cinematic anamorphic widescreen, dramatic volumetric lighting, rich color grading, "
         "fine film grain, highly detailed, 35mm")

CHAPTERS = [
    (0, "PROLOGUE"),
    (1, "THE EMBER VILLAGE"),
    (2, "THE COMING STORM"),
    (3, "THE OATH"),
    (4, "THE GATHERING"),
    (5, "THE MARCH"),
    (6, "FIRST BLOOD"),
    (7, "THE SIEGE"),
    (8, "THE DARKEST HOUR"),
    (9, "THE DUEL"),
    (10, "DAWN"),
]

def _s(id_, ch, prio, prompt):
    return {"id": id_, "ch": ch, "prio": prio, "prompt": prompt + ", " + STYLE}

SHOTS = [
    # ---------- PROLOGUE ----------
    _s("P_01", 0, "E", "Misty highland valley at dawn, an ancient stone watchtower standing on a ridge above a winding river, golden light breaking through thick fog, distant mountains, birds circling, slow aerial push-in"),
    _s("P_02", 0, "X", "Slow aerial view drifting over a peaceful highland village of timber and stone houses with thatched roofs, woodsmoke rising from chimneys, terraced fields, pine forest and snow-capped mountains beyond, sunrise light"),

    # ---------- I. THE EMBER VILLAGE ----------
    _s("I_01", 1, "E", HERO + " walking through a lively village market street at golden hour, villagers greeting him warmly, children running beside him, baskets of grain and bread, warm sunlight"),
    _s("I_02", 1, "E", HERO + " hammering a glowing sword blade on an anvil inside a dark stone forge, sparks flying, firelight dancing on his face, close-up, glowing orange metal"),
    _s("I_03", 1, "E", HERO + " standing with " + WOMAN + " on a wooden bridge over a sparkling mountain stream, both smiling gently, golden hour, village and fields behind them, warm romantic light"),
    _s("I_04", 1, "X", ELDER + " sitting by a stone hearth carving a small wooden wolf with a knife, village children listening to his story, warm firelight, cozy interior"),
    _s("I_05", 1, "X", "Villagers harvesting golden wheat in terraced highland fields at sunset, sickles in hand, wind moving through the grain, dramatic clouds and mountains behind, timeless rural scene"),
    _s("I_06", 1, "X", HERO + " training with a wooden sword at dusk in a village courtyard, villagers watching and smiling, warm lantern light, dust rising with each strike"),
    _s("I_07", 1, "E", "Close-up of a blacksmith quenching a glowing sword blade in a stone trough, hissing steam rising, sparks, forge interior, orange light on water"),
    _s("I_08", 1, "X", HERO + " standing on a grassy hill at sunset overlooking the village of timber houses, smoke rising from hearths, his dark red cloak moving in the wind, hand resting on his sword hilt, peaceful, wide"),
    _s("I_09", 1, "E", "Village festival at night, bonfires blazing, villagers dancing in a ring, hanging lanterns, " + HERO + " and " + WOMAN + " watching together, warm firelight, joyful atmosphere"),

    # ---------- II. THE COMING STORM ----------
    _s("II_01", 2, "E", "Dark storm clouds rolling over mountain peaks toward a peaceful valley village, lightning flickering inside the clouds, ominous twilight, wide cinematic landscape"),
    _s("II_02", 2, "E", "Black-armored raiders on war horses emerging from a misty pine forest at dusk, tattered black banners, burning torches, cold blue light, menacing slow advance"),
    _s("II_03", 2, "X", "A breathless village scout running down a muddy hill path at dusk toward a timber village, waving his arms in alarm, stormy sky behind him"),
    _s("II_04", 2, "E", "Villagers barricading the wooden village gate with carts, barrels and timber beams at night, torches flickering, frightened faces, frantic energy"),
    _s("II_05", 2, "E", "Raiders on horseback setting fire to a thatched village house at night, flames climbing into the dark sky, sparks and embers swirling, black silhouettes"),
    _s("II_06", 2, "E", HERO + " fighting a black-armored raider in a burning village street at night, blades clashing, embers swirling, orange firelight against blue night"),
    _s("II_07", 2, "E", WOMAN + " pulling a frightened child through a smoke-filled alley between burning houses at night, fear in her eyes, orange fire glow, drifting sparks"),
    _s("II_08", 2, "X", ELDER + " swinging a heavy axe at the village gate, defending against black-armored raiders at night, fire and smoke behind him, fierce, dynamic"),
    _s("II_09", 2, "E", "Burning village at night seen from a hillside: flames and tall smoke columns, raiders riding away, " + HERO + " kneeling among ruins in the foreground, despair, ash falling"),

    # ---------- III. THE OATH ----------
    _s("III_01", 3, "E", HERO + " walking slowly through the smoldering ruins of the village at grey dawn, charred beams, ash falling like snow, broken carts, smoke drifting, emptiness"),
    _s("III_02", 3, "E", HERO + " kneeling before a fresh grave mound marked by a simple wooden sword and a green shawl, head bowed, misty dawn, trampled earth, grief"),
    _s("III_03", 3, "E", "Extreme close-up of " + HERO + "'s face covered in soot and ash, tears cutting through crimson war paint, eyes opening with fierce resolve, sunrise rim light"),
    _s("III_04", 3, "X", HERO + " gently closing the eyes of a fallen grey-bearded elder warrior wrapped in a fur mantle, dawn light on the ruins, sorrowful, respectful"),
    _s("III_05", 3, "E", HERO + " standing on a cliff edge at sunrise, raising his broadsword high with both hands toward the sky, cloak whipping in the wind, vast mountains and valley behind, epic wide shot"),
    _s("III_06", 3, "X", HERO + " driving his sword into the earth before a row of village graves, kneeling in the wind, grey dawn, ash in the air, solemn oath"),
    _s("III_07", 3, "E", HERO + " walking away from the smoking ruins toward the mountains, seen from behind, dark red cloak and sword, sunrise breaking on the horizon ahead, determined stride"),

    # ---------- IV. THE GATHERING ----------
    _s("IV_01", 4, "E", HERO + " entering a rugged mountain war camp of hide tents, red banners and cookfires at dusk, battle-hardened warriors turning to look at him, firelight"),
    _s("IV_02", 4, "E", "A scarred bearded chieftain with a fur cloak and two axes embracing " + HERO + " before a great war tent at dusk, campfires behind them, warm firelight"),
    _s("IV_03", 4, "E", "Warriors sharpening swords and lacing leather armor around a campfire at night, sparks rising, orange light on weathered faces, tension before battle"),
    _s("IV_04", 4, "E", "A war council around a rough wooden table inside a great tent: chieftains leaning over a map with daggers, candlelight, " + HERO + " standing resolute, shadows"),
    _s("IV_05", 4, "E", HERO + " addressing a crowd of assembled warriors at night, raising his sword high, torches blazing, warriors listening, firelight on determined faces"),
    _s("IV_06", 4, "E", "Hundreds of warriors raising spears and swords in salute, a forest of blades against the misty dawn sky, red banners flying, cheering, epic low angle"),
    _s("IV_07", 4, "X", "A bearded warrior blowing a long curved war horn on a rocky outcrop at dusk, breath misting, campfires and banners below, dramatic sky"),
    _s("IV_08", 4, "X", "Craftsmen painting a red ember emblem onto round wooden shields in a sunlit camp, brushes and pigment pots, shields stacked nearby, steady rhythmic work"),
    _s("IV_09", 4, "X", HERO + " standing to have a new dark steel shoulder plate strapped on by a smith, forge firelight, close-up, quiet determination"),

    # ---------- V. THE MARCH ----------
    _s("V_01", 5, "E", "A great army marching along a mountain road at dawn, a long column of spears and red banners stretching into the distance, mist filling the valleys, wide epic shot"),
    _s("V_02", 5, "E", HERO + " riding at the head of the marching army on a dark horse, cloak flowing behind, red banners and soldiers following, dramatic mountain road, golden morning light"),
    _s("V_03", 5, "X", "Close-up of leather boots and horse hooves marching through shallow river water and mud, ripples and reflections, rhythmic steps, morning light"),
    _s("V_04", 5, "E", "The army crossing a massive stone bridge over a deep misty gorge at sunrise, banners and spears, fog swirling below, epic wide angle"),
    _s("V_05", 5, "X", "Soldiers lighting torches along the marching column at dusk, flames flickering one by one, tired faces, purple and orange sky"),
    _s("V_06", 5, "E", "The army winding through a dense ancient pine forest, columns of light piercing the canopy, banners and spears, slow cinematic push-in"),
    _s("V_07", 5, "X", "A lone scout on a rocky ridge at sunset signaling down to the marching army below, arm raised, red banner fluttering, vast landscape"),
    _s("V_08", 5, "E", "A vast army camp at night on a hillside, hundreds of campfires glowing under a starry sky, silhouettes of soldiers and banners, epic wide shot"),
    _s("V_09", 5, "E", "A dark fortress with towering black stone walls and towers on a cliff above a plain, storm clouds gathering behind it, seen across a river from a distant hillside, foreboding"),

    # ---------- VI. FIRST BLOOD ----------
    _s("VI_01", 6, "E", "Forest ambush: black-armored raiders bursting from ferns and bushes with axes and spears, arrows flying, startled soldiers, dawn mist between tall trees, dynamic"),
    _s("VI_02", 6, "E", HERO + " deflecting a flying arrow with his broadsword in a forest clearing, sparks, startling motion, morning light shafts through smoke"),
    _s("VI_03", 6, "E", "Two shield walls colliding in a forest clearing, spears and painted shields crashing together, warriors shouting, leaves and dust flying, low angle"),
    _s("VI_04", 6, "E", HERO + " fighting in a chaotic forest melee, heavy sword swing cutting down a black-armored raider, leaves and dirt flying, fierce expression, dynamic motion"),
    _s("VI_05", 6, "X", "Extreme close-up of two swords clashing, bright sparks and steel, gloved hands, blurred battle behind, dramatic light"),
    _s("VI_06", 6, "X", "A wounded soldier being pulled to his feet by a comrade in the middle of a forest skirmish, arrows stuck in shields around them, smoke and sunbeams"),
    _s("VI_07", 6, "E", HERO + " dragging a wounded soldier behind a mossy rock while arrows thud into the ground beside them, forest battle behind, urgent, dust and mist"),
    _s("VI_08", 6, "E", "Aftermath of a forest skirmish: weary warriors standing among fallen black-armored raiders, raising swords in tired triumph, shafts of light in drifting mist, " + HERO + " among them"),
    _s("VI_09", 6, "X", "Soldiers burning a captured black enemy banner over a campfire at dusk, sparks rising, weary faces lit by flame, red banners of the army behind"),

    # ---------- VII. THE SIEGE ----------
    _s("VII_01", 7, "E", "Massive wide shot of the black stone fortress on its cliff above a burning plain, towers and dark banners, stormy dusk light, smoke drifting across the walls"),
    _s("VII_02", 7, "E", "The hero's army arrayed in formation before the fortress at dawn, rows of spears, shields and red banners, the black walls looming in the distance, epic wide"),
    _s("VII_03", 7, "E", "Wooden trebuchets releasing flaming projectiles at dusk, crew hauling ropes, fire glow on their faces, smoke trailing across the sky"),
    _s("VII_04", 7, "E", "Flaming boulders smashing into a black stone fortress wall at night, explosion of sparks, stone debris and fire, dramatic slow motion"),
    _s("VII_05", 7, "E", "Archers on a ridge loosing a volley of flaming arrows into the twilight sky, glowing arcs of fire against dark clouds, close and wide rhythm"),
    _s("VII_06", 7, "E", "Soldiers carrying a heavy wooden battering ram under a timber roof toward a huge fortress gate, arrows raining down, shields raised overhead, mud and smoke"),
    _s("VII_07", 7, "E", "Siege ladders slamming against black fortress walls, warriors climbing under falling rocks, arrows and burning oil, fire and chaos, low angle"),
    _s("VII_08", 7, "E", HERO + " leading a charge across a wooden bridge toward a burning fortress gate, sword raised high, soldiers charging behind him, fire and smoke, epic wide"),
    _s("VII_09", 7, "X", "Black-armored defenders on the fortress wall firing arrows down at attackers, fire braziers behind them, night sky, ruthless faces"),
    _s("VII_10", 7, "E", "The great wooden fortress gate splintering inward in flame and dust, warriors pouring through the breach, glowing embers, chaotic wide shot"),

    # ---------- VIII. THE DARKEST HOUR ----------
    _s("VIII_01", 8, "E", "Night battle inside the fortress courtyard: rain pouring, fires burning, warriors fighting in mud, lightning flashing, chaotic wide shot"),
    _s("VIII_02", 8, "E", ELDER + " dueling a huge black-armored brute in the rain inside the fortress courtyard, axe against sword, torchlight and sparks, desperate, mud and fire"),
    _s("VIII_03", 8, "E", ELDER + " falling to his knees, wounded, reaching out toward " + HERO + " in the rain, torchlight and fire behind, tragic slow motion"),
    _s("VIII_04", 8, "E", HERO + " cradling the dying " + ELDER + " in the rain, face contorted with grief and rage, firelight on their faces, tragic close-up"),
    _s("VIII_05", 8, "E", HERO + " rising alone with a bloodied sword in the rain, burning courtyard behind him, dark keep towers ahead, lightning splitting the sky, hero shot"),
    _s("VIII_06", 8, "X", WARLORD + " standing at the top of the stone stairs of the keep, drawing his greatsword, firelight behind him, rain falling, menacing"),
    _s("VIII_07", 8, "X", HERO + " surrounded by black-armored enemies closing in from all sides in a burning courtyard at night, sword ready, rain and embers, defiant"),
    _s("VIII_08", 8, "E", HERO + " standing before the towering doors of the dark keep, sword in hand, storm raging, lightning behind the towers, rain streaming down, wide low angle"),

    # ---------- IX. THE DUEL ----------
    _s("IX_01", 9, "E", HERO + " entering the great hall of the fortress, burning rafters and torn red banners above, rain falling through a broken roof, sword ready, smoke drifting"),
    _s("IX_02", 9, "E", WARLORD + " descending a stone staircase inside the burning great hall, raising his curved greatsword, firelight on black armor, menacing slow steps"),
    _s("IX_03", 9, "X", "Split-second close-up of " + HERO + "'s fierce eyes and the black horned helmet of the enemy warlord facing each other, fire reflections, tension"),
    _s("IX_04", 9, "E", HERO + " and " + WARLORD + " clashing swords in the burning great hall, a shower of bright sparks, wide dramatic shot, fire and falling embers"),
    _s("IX_05", 9, "E", HERO + " ducking under a heavy swing from " + WARLORD + " and counter-attacking, dynamic sword fight in the burning hall, sparks, rain, firelight"),
    _s("IX_06", 9, "E", WARLORD + " disarming " + HERO + " with a brutal blow, the hero's sword skittering across the stone floor, hero on one knee, desperate moment"),
    _s("IX_07", 9, "E", HERO + " grabbing a fallen sword from the stone floor and rising with a roar, fire blazing behind him, rain and embers, defiant close-up"),
    _s("IX_08", 9, "E", HERO + " driving his sword into the chest of " + WARLORD + ", the warlord collapsing, dramatic wide shot in the burning hall, embers and rain"),
    _s("IX_09", 9, "X", HERO + " standing exhausted over the fallen warlord, the great curved sword shattered on the floor, burning great hall behind, rain falling, quiet victory"),

    # ---------- X. DAWN ----------
    _s("X_01", 10, "E", "Dawn after the battle: pale golden light breaking through smoke above the fortress, rain stopping, exhausted survivors standing among the ruins, quiet awe, wide"),
    _s("X_02", 10, "E", HERO + " walking out of the smoking fortress gates carrying a torn black enemy banner, exhausted, sunrise glowing behind him, embers drifting, slow motion"),
    _s("X_03", 10, "E", "The army raising swords and spears in salute to " + HERO + " on the plain at sunrise, cheering, red banners, golden light, epic wide shot"),
    _s("X_04", 10, "E", HERO + " planting his sword in the earth on a hilltop overlooking the peaceful valley and village, cloak moving gently in the wind, sunrise, serene and triumphant"),
    _s("X_05", 10, "X", "Villagers rebuilding timber houses in warm morning light, fresh wooden frames, smoke from cooking fires, children running, hopeful atmosphere"),
    _s("X_06", 10, "E", WOMAN + " running to embrace " + HERO + " on the village road at sunrise, emotional reunion, warm golden light, mountains behind"),
    _s("X_07", 10, "X", HERO + " seated by the hearth inside a simple village house with villagers, sword leaning against the wall, peaceful firelight, quiet contentment"),
    _s("X_08", 10, "E", HERO + " standing with " + WOMAN + " and the villagers on a ridge at sunrise, looking out over the peaceful valley, warm light, hopeful ending, wide"),
    _s("X_09", 10, "X", "Final aerial shot rising over the peaceful valley at sunrise, village smoke rising, golden mountains, river glinting, birds in the sky, serene"),

    # ---------- EXTRA STORM / SIEGE BEAUTY SHOTS ----------
    _s("II_10", 2, "X", "A riderless horse galloping through a burning village street at night, flames and embers, sparks swirling, dramatic silhouette"),
    _s("V_10", 5, "X", "Red war banners fluttering in strong wind against a dramatic sunset sky, close-up, fabric rippling, epic atmosphere"),
    _s("VII_11", 7, "X", "A siege tower rolling slowly toward the black fortress walls at dusk, soldiers pushing behind shields, flaming arrows streaking overhead"),
    _s("VIII_09", 8, "X", "Rain pouring onto a fallen red banner in the muddy fortress courtyard at night, firelight reflecting in puddles, slow motion, somber"),
]

def job_order():
    ess = [s for s in SHOTS if s["prio"] == "E"]
    ext = [s for s in SHOTS if s["prio"] != "E"]
    # interleave extras by chapter
    by_ch = {}
    for s in ext:
        by_ch.setdefault(s["ch"], []).append(s)
    inter = []
    while any(by_ch.values()):
        for ch in sorted(list(by_ch.keys())):
            if by_ch[ch]:
                inter.append(by_ch[ch].pop(0))
    return ess + inter

if __name__ == "__main__":
    print("total", len(SHOTS), "essential", sum(1 for s in SHOTS if s["prio"]=="E"), "extra", sum(1 for s in SHOTS if s["prio"]!="E"))
    for ch, name in CHAPTERS:
        ss = [s for s in SHOTS if s["ch"] == ch]
        print(ch, name, len(ss), "E:", sum(1 for s in ss if s["prio"]=="E"))
    print("first in job order:", [s["id"] for s in job_order()[:12]])
