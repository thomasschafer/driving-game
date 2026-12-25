"""
When each street was built, which decides what its houses, gardens and fences look like. OpenStreetMap doesn't say, so this is
judged from openly licensed photos, the plan of each estate, and the pitch of its roofs in the survey.
"""
from streets import seeded

VICTORIAN = """North Street;Station Road;Farncombe Street;Saint John's Street;Grays Road;Wolseley Road;Tottenham Road;Owen Road;Perrior Road;Fern Road;Victoria Road;Carlos Street;Croft Road;Latimer Road;South Street;Queen Street;
Upper Queen Street;Town End Street;King's Road;George Road;Lower Manor Road;Hare Lane;Nightingale Road;Farncombe Hill;Crownpits Lane;Pound Lane;Mint Street;Church Street;Cow Lane;Great George Street;Lower South Street;Molyneux Road;
Phillips Cottages;Allden Cottages;Ockford Road;Seymour Road;Bridge Street;Wharf Street;The Mint;Moss Lane;Mill Lane;Summers Road;Catteshall Road;Bourne Road;Pound Close;Town End Close;Dean Road;Wood Road;Wey Road;Field View Cottages"""
VILLA = """Frith Hill Road;Charterhouse Road;Deanery Road;Ramsden Road;Holloway Hill;Filmer Grove;College Hill;Peperharow Road;Grosvenor Road;Knoll Road;Brighton Road;Busbridge Lane;Ashstead Lane;Tuesley Lane;Hurtmore Road;Nightingale Road;
Munstead Heath Road;Hambledon Road;Home Farm Road;Heath Lane;Priorsfield Road;Shadyhanger;Hampton Manor;The Avenue;The Drive;Summerhouse Road;Oakdene Road;Quarter Mile Road;Hurtmore Chase;Stakes Corner Road;Furze Lane;New Pond Road;
Westbrook Road;McAlmont Ridge;Mark Way;Priors Hatch Lane;Alldens Lane;Guildford Road;Old Rectory Gardens;The Close"""
COTTAGE = """Eashing Lane;Halfway Lane;Wood Farm Lane;Summers Lane;North Munstead Lane;Sandy Lane;Off Upper Manor Road;Scizdons Climb;Quarry Hill;Binscombe;Quarry Road;Summer Hill;Staff Cottages;Station Lane;Binscombe Lane"""
INTERWAR = """Meadrow;Hallam Road;Llanaway Road;Cliffe Road;Upper Manor Road;Elizabeth Road;Combe Road;Warren Road;Portsmouth Road;Shackstead Lane;Twycross Lane;Park Road;Minster Road;Catteshall Lane;Pullman Lane;South Hill;The Fairway;Lammas Road;
Franklyn Road;Loseley Road;Willow Road;Ormonde Road;Richmond Road;St Anne's Road;Tudor Road;Tudor Circle;Silo Road;Green Lane;Chalk Road;Cliffe Rise"""
COUNCIL = """Ockford Ridge;The Oval;Binscombe Crescent;Miltons Crescent;Oak Mead;Northbourne;Long Gore;Birch Road;Birch Circle;More Road;More Circle;Barnes Road;Pondfield Road;Lone Ash Road;Nursery Road;The Circle;Elm Road;Sycamore Avenue;Hillside Way;
Furze Close;Badgers Close;Aarons Hill;Eastern Road;Marshall Road;Bramswell Road;Spring Grove;Orchardfield Road;Hawthorn Road;Ock Way;Harrow Lane;Field Lane;Green Hill Close;Silo Close;Silo Drive;The Horseshoe;Alvernia Close"""
MODERN = """Wey Court;Wey Court Close;Blackburn Way;Admiral Way;Penstock Mews;Greensand Place;Cornfields;Rosa Close;Carex Close;Harvest Hill;Old Station Way;Old Station Road;Waterside Close;Waterbrook Place;Watersedge Drive;Weyview Gardens;Broadwater Lake;
Camargue Place;Warramill Road;Heathfield Close;Whitebeam Way;Redwing Avenue;Grayling Close;Otterhound Drive;Sorrel Close;Chervil Close;Elderflower Walk;Sage Grove;Clover Lea;Old Barn View;Wellington Place;Baden Powell Court;Bengal Close;Mayen Road;
Overbrook;Primrose Ridge;White Star Close;Ivybank;Fernden Rise;Weston Close;Coopers Rise;Langham Close;Huxley Close;Stuart Court;Catteshall Hatch;Padfoot Road;Downer Meadow;Little Kiln;Knoll Quarry;Bargate Rise"""
NAMED = {name.strip(): era for era, names in dict(villa=VILLA, victorian=VICTORIAN, cottage=COTTAGE, interwar=INTERWAR, council=COUNCIL, modern=MODERN).items() for name in names.replace("\n", "").split(";")}


def era_of(name, kind):
    """victorian, villa, cottage, interwar, council, estate (1960 to 1985) or modern."""
    if name in NAMED:
        return NAMED[name]
    if kind == "unclassified" and name.endswith("Lane"):
        return "cottage"
    # Most of what's left are closes and drives of the 1960s and 70s.
    return seeded("era", name).choices(("estate", "modern", "council"), (.7, .15, .15))[0] if name else "estate"


# Who lives behind what: the share of each kind of front boundary, in the order of plots.KINDS (hedge, wall, wall and hedge, pickets, railings, open, stone).
FRONTS = {
    "victorian": (.14, .40, .20, .06, .12, .05, .10), "villa": (.36, .10, .20, .03, .03, .05, .26), "cottage": (.36, .06, .10, .12, .0, .10, .28), "interwar": (.34, .24, .20, .05, .02, .10, .08),
    "council": (.36, .14, .06, .14, .06, .22, .0), "estate": (.18, .18, .05, .04, .0, .55, .0), "modern": (.16, .10, .03, .05, .14, .52, .0),
}
