from underwriter.rules.engine import Rule, RulesEngine, parse_yes_no, resolve_field


def test_yes_no_parser() -> None:
    assert parse_yes_no("Yes – we carry coverage") is True
    assert parse_yes_no("No – the firm does not") is False
    assert parse_yes_no("") is None


def test_reject_on_yes_g_question() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "GQ-02",
                    "field_prefix": "G2:",
                    "operator": "yes_no",
                    "polarity": "yes_fails",
                    "action": "REJECT",
                    "citation": "GQ-02",
                }
            )
        ]
    )
    result = engine.evaluate(
        {"G2: Are athletic teams sponsored?": "Yes – we sponsor a softball team"}
    )
    assert result.outcome == "REJECT"
    assert result.fired[0].id == "GQ-02"


def test_workers_comp_no_fails_when_employees() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "GQ-07",
                    "field_prefix": "G7:",
                    "operator": "yes_no",
                    "polarity": "no_fails",
                    "action": "REJECT",
                    "citation": "GQ-07",
                    "when": [{"field": "NO. OF EMPLOYEES", "operator": ">", "value": 0}],
                }
            )
        ]
    )
    fired = engine.evaluate(
        {
            "G7: Any Workers Compensation carried?": "No – we do not carry WC",
            "NO. OF EMPLOYEES": "5",
        }
    )
    assert fired.outcome == "REJECT"
    skipped = engine.evaluate(
        {
            "G7: Any Workers Compensation carried?": "No",
            "NO. OF EMPLOYEES": "0",
        }
    )
    assert skipped.outcome == "PASS"


def test_unclear_on_unparseable_yes_no() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "GQ-01",
                    "field_prefix": "G1:",
                    "operator": "yes_no",
                    "polarity": "yes_fails",
                    "action": "REJECT",
                    "citation": "GQ-01",
                }
            )
        ]
    )
    result = engine.evaluate({"G1: hazardous?": "not sure"})
    assert result.outcome == "UNCLEAR"


def test_revenue_gt_and_field_alias() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "BOP-REST-001",
                    "field": "annual_revenue",
                    "operator": ">",
                    "value": 5_000_000,
                    "action": "REJECT",
                    "citation": "revenue cap",
                    "business_types": ["restaurant"],
                }
            )
        ]
    )
    hit = engine.evaluate({"ANNUAL SALES": "$6,200,000"}, business_type="Restaurants")
    assert hit.outcome == "REJECT"
    miss = engine.evaluate({"ANNUAL SALES": "$250000"}, business_type="Restaurants")
    assert miss.outcome == "PASS"
    other = engine.evaluate({"ANNUAL SALES": "$6,200,000"}, business_type="Bakery")
    assert other.outcome == "PASS"


def test_refer_on_missing_requirement() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "BOP-REST-002",
                    "field": "sprinkler_system",
                    "operator": "missing",
                    "action": "REFER",
                    "citation": "sprinkler required",
                }
            )
        ]
    )
    assert engine.evaluate({}).outcome == "REFER"
    assert engine.evaluate({"SPRINKLER PERCENTAGE": "75"}).outcome == "PASS"


def test_logistic_cap_rule() -> None:
    engine = RulesEngine(
        [
            Rule.from_dict(
                {
                    "id": "BOP-LOGIT-001",
                    "operator": "logistic_cap",
                    "value": 1.75,
                    "action": "REJECT",
                    "citation": "logit",
                }
            )
        ],
        logistic_threshold=1.75,
    )
    # Extreme building age / claims / sales to push cap over 1.75.
    fields = {
        "SIC": "5812",
        "Year Built": "1920",
        "Square Feet": "50000",
        "Building limit": "5000000",
        "Distance to hydrant": "2000",
        "ANNUAL SALES": "5000000",
    }
    enrichment = {"Number of Claims": 8}
    result = engine.evaluate(fields, enrichment)
    assert result.outcome == "REJECT"


def test_resolve_field_prefix() -> None:
    fields = {"G1: Do you store hazardous material?": "No"}
    assert resolve_field(fields, "G1: Do you store hazardous material?") == "No"
