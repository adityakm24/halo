"""The semantic vocabularies a scenario is drawn from.

The shipped corpus names its entities `a::""` and `r::r::r::r::a::""`, which is
structural diversity with no meaning in it. The corpora we have to transfer to are
written about treasury mandates and clinical records, so each domain here supplies
real entity types, realistic ids and attribute names a reviewer would recognise.

The pools are much larger than one task uses. A task samples a world from them, and
how many distinct worlds there are is what caps the size of a batch: two tasks in one
domain sit near the character-shingle measure's floor whatever they say, so the
near-duplicate filter saturates once the pools are exhausted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    """One subject area: the entity types, ids and attribute names a scenario uses.

    The slots are fixed so every pattern can be written once and instantiated against
    any domain; only the names change.
    """

    name: str
    principal_type: str
    team_type: str
    division_type: str
    resource_type: str
    folder_type: str
    vault_type: str
    #: Each action group with the actions that belong to it, so a group means what its name
    #: says. Assigning actions to groups by position put an amend action in a read-only group.
    action_groups: tuple[tuple[str, tuple[str, ...]], ...]
    principal_ids: tuple[str, ...]
    team_ids: tuple[str, ...]
    division_ids: tuple[str, ...]
    resource_ids: tuple[str, ...]
    folder_ids: tuple[str, ...]
    vault_ids: tuple[str, ...]
    #: Attribute names. `clearance`/`limit` are Long, `unit` a String, `regions` a Set of
    #: String, `on_call` a Bool on the principal; `classified` a Bool, `sensitivity` a Long,
    #: `unit` a String and `owner` an entity reference on the resource.
    clearance_attr: str
    limit_attr: str
    unit_attr: str
    regions_attr: str
    on_call_attr: str
    classified_attr: str
    sensitivity_attr: str
    owner_attr: str
    #: An attribute no entity carries, so a policy reading it errors and is skipped.
    absent_attr: str
    #: Further leaf types, so an OpenFGA model can reach the 11 types the external corpus
    #: tops out at rather than the 2 to 5 the shipped one carries.
    extra_types: tuple[str, ...]
    #: Relation names an OpenFGA model grants directly. Per domain rather than shared:
    #: one generic set across every domain left two models in different subject areas
    #: reading almost alike, because the role names are most of the model's text.
    role_names: tuple[str, ...]
    region_values: tuple[str, ...]
    unit_values: tuple[str, ...]
    context_flag: str
    context_amount: str


TREASURY = Domain(
    name="treasury",
    principal_type="Employee",
    team_type="Team",
    division_type="Division",
    resource_type="Account",
    folder_type="Mandate",
    vault_type="Portfolio",
    action_groups=(
        ("writeMoney", ("ApprovePayment", "InitiateTransfer", "AmendMandate", "ReleaseHold")),
        ("readOnly", ("ViewBalance", "ListMandates")),
    ),
    principal_ids=(
        "a.okafor", "r.lindqvist", "m.delacroix", "s.nakamura", "t.abebe", "j.whitfield",
        "p.iyer", "c.mbatha", "d.rossi", "k.halvorsen", "n.ferreira", "v.tsygankov",
        "l.osei", "b.marchetti", "e.svoboda", "h.aldabbagh", "g.ostrowski", "y.matsuda",
        "f.bouchard", "w.kimathi", "i.sandoval", "o.vanderberg", "z.rahman", "q.lindholm",
    ),
    team_ids=(
        "payments-ops", "mandate-review", "treasury-controls", "liquidity-desk",
        "counterparty-risk", "settlements", "collateral-ops", "reconciliation",
    ),
    division_ids=("finance-emea", "finance-apac", "finance-amer", "finance-group"),
    resource_ids=(
        "acc-4417", "acc-9023", "acc-1182", "acc-7756", "acc-2390", "acc-6604",
        "acc-8871", "acc-3145", "acc-5028", "acc-7319", "acc-1960", "acc-4483",
        "acc-2857", "acc-9712", "acc-6135", "acc-3908", "acc-5571", "acc-8264",
        "acc-1703", "acc-4096",
    ),
    folder_ids=(
        "wire-approvals", "standing-orders", "intraday-limits", "custody-instructions",
        "fx-hedges", "sweep-rules", "escrow-terms",
    ),
    vault_ids=("q4-mandates", "treasury-master", "legacy-mandates", "shadow-book"),
    clearance_attr="clearance",
    limit_attr="approvalLimit",
    unit_attr="desk",
    regions_attr="regions",
    on_call_attr="dualControl",
    classified_attr="restricted",
    sensitivity_attr="exposureBand",
    owner_attr="mandateHolder",
    absent_attr="secondaryBadge",
    extra_types=("instruction", "statement", "reconciliation", "attestation", "ledger"),
    role_names=(
        "mandate_holder",
        "payment_approver",
        "desk_head",
        "settlement_clerk",
        "risk_reviewer",
        "custodian",
        "controller",
        "signatory",
        "reconciler",
        "delegate",
    ),
    region_values=("emea", "apac", "latam", "namer"),
    unit_values=("fx", "rates", "custody", "credit"),
    context_flag="stepUpAuth",
    context_amount="amount",
)

CLINICAL = Domain(
    name="clinical",
    principal_type="Clinician",
    team_type="CareTeam",
    division_type="Service",
    resource_type="Record",
    folder_type="Episode",
    vault_type="Ward",
    action_groups=(
        ("clinicalWrite", ("AmendRecord", "DischargePatient", "OrderTest", "SealNote")),
        ("clinicalRead", ("ReadRecord", "ListEpisodes")),
    ),
    principal_ids=(
        "dr.achebe", "dr.sorensen", "n.vasquez", "dr.ramanathan", "n.okonkwo", "dr.haugen",
        "dr.bellucci", "n.pereira", "dr.adeyemi", "dr.kowalczyk", "n.thorsen", "dr.nakagawa",
        "dr.eriksen", "n.alvarez", "dr.mwangi", "dr.lindholm", "dr.fitzpatrick", "n.oyelaran",
        "dr.vasilenko", "dr.santoro", "n.bergstrom", "dr.chaudhary", "dr.leclerc", "n.mbeki",
    ),
    team_ids=(
        "cardiology-oncall", "ward-b-nursing", "records-governance", "acute-triage",
        "palliative-team", "theatre-list", "outreach-nursing", "infection-control",
    ),
    division_ids=("acute-medicine", "outpatients", "emergency-care", "community-health"),
    resource_ids=(
        "rec-00831", "rec-01942", "rec-02277", "rec-03518", "rec-04166", "rec-05703",
        "rec-06284", "rec-07015", "rec-08390", "rec-09127", "rec-10448", "rec-11205",
        "rec-12663", "rec-13891", "rec-14207", "rec-15534", "rec-16680", "rec-17912",
        "rec-18045", "rec-19376",
    ),
    folder_ids=(
        "episode-4471", "episode-5590", "episode-6632", "episode-7118", "episode-8205",
        "episode-9340", "episode-1057",
    ),
    vault_ids=("ward-b", "ward-d", "archive-ward", "day-unit"),
    clearance_attr="accessTier",
    limit_attr="caseloadCap",
    unit_attr="specialty",
    regions_attr="sites",
    on_call_attr="onCall",
    classified_attr="sealed",
    sensitivity_attr="sensitivityBand",
    owner_attr="responsibleClinician",
    absent_attr="locumWaiver",
    extra_types=("referral", "prescription", "discharge_note", "consent", "pathway"),
    role_names=(
        "responsible_clinician",
        "care_lead",
        "ward_nurse",
        "consultant",
        "records_officer",
        "prescriber",
        "supervisor",
        "locum",
        "safeguarding_lead",
        "delegate",
    ),
    region_values=("st-marys", "northfield", "riverside", "eastgate"),
    unit_values=("cardiology", "oncology", "general", "paediatrics"),
    context_flag="breakGlass",
    context_amount="recordAgeDays",
)

PLATFORM = Domain(
    name="platform",
    principal_type="Engineer",
    team_type="Squad",
    division_type="Org",
    resource_type="Service",
    folder_type="Namespace",
    vault_type="Cluster",
    action_groups=(
        ("mutate", ("Deploy", "RollBack", "RotateSecret", "ScaleOut")),
        ("inspect", ("ReadLogs", "ListServices")),
    ),
    principal_ids=(
        "k.yilmaz", "p.andersson", "l.moreau", "d.oyelaran", "h.takeda", "c.novak",
        "s.bhattacharya", "m.ivanov", "r.fitzgerald", "a.nurmi", "t.oyibo", "g.lefebvre",
        "w.schneider", "j.barros", "f.makhoul", "o.laurent", "b.kaczmarek", "v.nakamura",
        "e.dlamini", "n.korhonen", "u.pereira", "x.rodriguez", "i.hassan", "y.bergman",
    ),
    team_ids=(
        "edge-runtime", "release-eng", "security-platform", "data-plane", "observability",
        "identity-core", "storage-eng", "network-fabric",
    ),
    division_ids=("infrastructure", "product-eng", "platform-security", "developer-tools"),
    resource_ids=(
        "svc-gateway", "svc-billing", "svc-identity", "svc-search", "svc-ledger",
        "svc-notify", "svc-ingest", "svc-registry", "svc-scheduler", "svc-audit",
        "svc-config", "svc-media", "svc-router", "svc-quota", "svc-session",
        "svc-webhook", "svc-metrics", "svc-archive", "svc-featureflag", "svc-pricing",
    ),
    folder_ids=("prod-eu", "prod-us", "prod-ap", "staging-eu", "sandbox", "prod-canary", "dr-site"),
    vault_ids=("cluster-blue", "cluster-green", "cluster-amber", "cluster-slate"),
    clearance_attr="trustLevel",
    limit_attr="blastRadiusCap",
    unit_attr="squad",
    regions_attr="regions",
    on_call_attr="onRota",
    classified_attr="tierZero",
    sensitivity_attr="criticality",
    owner_attr="serviceOwner",
    absent_attr="breakGlassGrant",
    extra_types=("deployment", "secret", "dashboard", "runbook", "incident"),
    role_names=(
        "service_owner",
        "release_manager",
        "on_call_engineer",
        "maintainer",
        "security_reviewer",
        "operator",
        "incident_commander",
        "approver",
        "observer",
        "delegate",
    ),
    region_values=("eu-west", "us-east", "ap-south", "sa-east"),
    unit_values=("edge-runtime", "release-eng", "security-platform", "data-plane"),
    context_flag="changeWindow",
    context_amount="replicaCount",
)

RECORDS = Domain(
    name="records",
    principal_type="Member",
    team_type="Workgroup",
    division_type="Agency",
    resource_type="Filing",
    folder_type="Docket",
    vault_type="Registry",
    action_groups=(
        ("amend", ("RedactFiling", "PublishFiling", "SealFiling", "TransferFiling")),
        ("consult", ("ViewFiling", "ListDockets")),
    ),
    principal_ids=(
        "e.baptiste", "w.mbeki", "f.ivanova", "g.castellanos", "y.farouk", "b.lindgren",
        "i.nwachukwu", "q.delgado", "u.saarinen", "z.petrovic", "a.hollandsworth", "c.bergeron",
        "n.rahimi", "s.oyelowo", "t.vikander", "m.aranda", "d.kowalski", "h.oduya",
        "j.marchetti", "k.thorvaldsen", "l.benitez", "o.mwangi", "p.schuster", "r.takahashi",
    ),
    team_ids=(
        "disclosure-unit", "records-office", "appeals-panel", "vetting-board",
        "freedom-of-information", "archive-desk", "redaction-team", "tribunal-clerks",
    ),
    division_ids=("civil-registry", "public-archive", "tribunal-service", "inspectorate"),
    resource_ids=(
        "fil-2201", "fil-3310", "fil-4428", "fil-5519", "fil-6627", "fil-7703",
        "fil-8814", "fil-9902", "fil-1148", "fil-2256", "fil-3367", "fil-4475",
        "fil-5583", "fil-6691", "fil-7784", "fil-8896", "fil-9017", "fil-1225",
        "fil-2338", "fil-3446",
    ),
    folder_ids=(
        "docket-88", "docket-91", "docket-104", "docket-117", "docket-126",
        "docket-139", "docket-152",
    ),
    vault_ids=("registry-central", "registry-north", "registry-sealed", "registry-overflow"),
    clearance_attr="vettingLevel",
    limit_attr="disclosureCap",
    unit_attr="unit",
    regions_attr="jurisdictions",
    on_call_attr="dutyOfficer",
    classified_attr="embargoed",
    sensitivity_attr="exemptionBand",
    owner_attr="caseOfficer",
    absent_attr="delegatedAuthority",
    extra_types=("exhibit", "transcript", "disclosure", "warrant", "notice"),
    role_names=(
        "case_officer",
        "disclosure_lead",
        "archivist",
        "vetting_officer",
        "panel_member",
        "registrar",
        "clerk",
        "redactor",
        "appeals_reviewer",
        "delegate",
    ),
    region_values=("national", "regional", "municipal", "overseas"),
    unit_values=("disclosure-unit", "records-office", "appeals-panel", "archive-desk"),
    context_flag="publicInterest",
    context_amount="pagesRequested",
)

CAMPUS = Domain(
    name="campus",
    principal_type="Staff",
    team_type="Faculty",
    division_type="College",
    resource_type="Assessment",
    folder_type="Module",
    vault_type="Programme",
    action_groups=(
        ("grading", ("RemarkScript", "ReleaseGrades", "AmendRubric", "WithdrawPaper")),
        ("viewing", ("ViewScript", "ListModules")),
    ),
    principal_ids=(
        "prof.ashworth", "dr.nkemelu", "t.sigurdsson", "dr.pelletier", "m.oyelaran", "dr.ganesan",
        "r.vuorinen", "dr.castellano", "a.mbatha", "dr.lindqvist", "s.pulkkinen", "dr.abubakar",
        "j.hallstrom", "dr.varga", "n.okafor", "dr.silveira", "e.kristiansen", "dr.mahmoud",
        "c.whitlock", "dr.tanaka", "f.bergqvist", "dr.oduya", "l.marchetti", "p.svensson",
    ),
    team_ids=(
        "exam-board", "quality-office", "school-of-law", "school-of-physics",
        "admissions-panel", "appeals-committee", "registry-staff", "teaching-support",
    ),
    division_ids=("college-of-science", "college-of-arts", "graduate-school", "central-registry"),
    resource_ids=(
        "asm-7781", "asm-2093", "asm-4416", "asm-6628", "asm-1174", "asm-9935",
        "asm-3357", "asm-5569", "asm-8802", "asm-1016", "asm-2248", "asm-4470",
        "asm-6692", "asm-7714", "asm-9036", "asm-1358", "asm-2580", "asm-3702",
        "asm-5924", "asm-8146",
    ),
    folder_ids=(
        "module-phy301", "module-law204", "module-cs115", "module-hist220",
        "module-med410", "module-eng102", "module-stat330",
    ),
    vault_ids=("programme-ug", "programme-pg", "programme-archive", "programme-exchange"),
    clearance_attr="examinerLevel",
    limit_attr="markingCap",
    unit_attr="school",
    regions_attr="campuses",
    on_call_attr="chiefExaminer",
    classified_attr="underAppeal",
    sensitivity_attr="confidentialityBand",
    owner_attr="moduleLeader",
    absent_attr="externalExaminerPass",
    extra_types=("transcript", "rubric", "submission", "appeal", "timetable"),
    role_names=(
        "module_leader",
        "chief_examiner",
        "marker",
        "moderator",
        "registrar",
        "tutor",
        "external_examiner",
        "invigilator",
        "appeals_officer",
        "delegate",
    ),
    region_values=("main-campus", "harbour-campus", "online", "partner-site"),
    unit_values=("school-of-law", "school-of-physics", "teaching-support", "registry-staff"),
    context_flag="boardInSession",
    context_amount="scriptsRequested",
)

DEPOT = Domain(
    name="depot",
    principal_type="Operator",
    team_type="Shift",
    division_type="Region",
    resource_type="Consignment",
    folder_type="Bay",
    vault_type="Depot",
    action_groups=(
        ("dispatch", ("ReleaseConsignment", "HoldConsignment", "AmendManifest", "Reroute")),
        ("lookup", ("ViewManifest", "ListBays")),
    ),
    principal_ids=(
        "o.adeleke", "v.hartikainen", "b.oyediran", "s.kowalczyk", "d.macharia", "t.jorgensen",
        "r.espinoza", "m.hakkinen", "a.chukwu", "l.petrov", "n.svendsen", "g.olawale",
        "c.mikkelsen", "k.ferreira", "i.olofsson", "j.nwosu", "h.laukkanen", "e.quintero",
        "p.johansson", "y.okonjo", "u.lindberg", "f.delgado", "w.rantanen", "z.moyo",
    ),
    team_ids=(
        "night-shift", "day-shift", "customs-desk", "hazmat-team",
        "yard-control", "cold-chain", "returns-desk", "linehaul",
    ),
    division_ids=("region-north", "region-south", "region-central", "region-ports"),
    resource_ids=(
        "con-55012", "con-66123", "con-77234", "con-88345", "con-99456", "con-10567",
        "con-21678", "con-32789", "con-43890", "con-54901", "con-65012", "con-76123",
        "con-87234", "con-98345", "con-19456", "con-20567", "con-31678", "con-42789",
        "con-53890", "con-64901",
    ),
    folder_ids=("bay-a1", "bay-b2", "bay-c3", "bay-d4", "bay-e5", "bay-cold1", "bay-quarantine"),
    vault_ids=("depot-eastdock", "depot-westfield", "depot-transit", "depot-bonded"),
    clearance_attr="handlingGrade",
    limit_attr="weightCap",
    unit_attr="line",
    regions_attr="corridors",
    on_call_attr="dutyManager",
    classified_attr="bonded",
    sensitivity_attr="hazardBand",
    owner_attr="consignee",
    absent_attr="customsOverride",
    extra_types=("manifest", "waybill", "inspection", "customs_entry", "pallet"),
    role_names=(
        "consignee",
        "duty_manager",
        "yard_controller",
        "customs_officer",
        "inspector",
        "handler",
        "dispatcher",
        "loader",
        "hazmat_officer",
        "delegate",
    ),
    region_values=("north-corridor", "south-corridor", "coastal", "inland"),
    unit_values=("linehaul", "cold-chain", "hazmat-team", "yard-control"),
    context_flag="sealIntact",
    context_amount="grossWeightKg",
)

DOMAINS = (TREASURY, CLINICAL, PLATFORM, RECORDS, CAMPUS, DEPOT)


def load_openrouter_domains() -> tuple[Domain, ...]:
    """Loads additional enterprise domains generated via OpenRouter, if present."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent / "openrouter_domains.json"
    if not path.exists():
        return ()
    payload = json.loads(path.read_text())
    out: list[Domain] = []
    for raw in payload.get("domains", []):
        out.append(
            Domain(
                name=raw["name"],
                principal_type=raw["principal_type"],
                team_type=raw["team_type"],
                division_type=raw["division_type"],
                resource_type=raw["resource_type"],
                folder_type=raw["folder_type"],
                vault_type=raw["vault_type"],
                action_groups=tuple((g, tuple(acts)) for g, acts in raw["action_groups"]),
                principal_ids=tuple(raw["principal_ids"]),
                team_ids=tuple(raw["team_ids"]),
                division_ids=tuple(raw["division_ids"]),
                resource_ids=tuple(raw["resource_ids"]),
                folder_ids=tuple(raw["folder_ids"]),
                vault_ids=tuple(raw["vault_ids"]),
                clearance_attr=raw["clearance_attr"],
                limit_attr=raw["limit_attr"],
                unit_attr=raw["unit_attr"],
                regions_attr=raw["regions_attr"],
                on_call_attr=raw["on_call_attr"],
                classified_attr=raw["classified_attr"],
                sensitivity_attr=raw["sensitivity_attr"],
                owner_attr=raw["owner_attr"],
                absent_attr=raw["absent_attr"],
                extra_types=tuple(raw["extra_types"]),
                role_names=tuple(raw["role_names"]),
                region_values=tuple(raw["region_values"]),
                unit_values=tuple(raw["unit_values"]),
                context_flag=raw["context_flag"],
                context_amount=raw["context_amount"],
            )
        )
    return tuple(out)


def load_all_domains() -> tuple[Domain, ...]:
    """Built-in domains plus any OpenRouter-generated domains on disk."""
    return (*DOMAINS, *load_openrouter_domains())
