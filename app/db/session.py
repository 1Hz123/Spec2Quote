"""Database engine, session factory, and deterministic seed catalog."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base, Product, QuoteRecord, TierDiscount

# Canonical 20 industrial SKUs aligned with the 20 generated synthetic specification files.
DEFAULT_PRODUCTS: list[dict[str, Any]] = [
    # --- Plain Text / Markdown Specs (6 SKUs) ---
    {
        "sku": "SQ-VLV-316L-DN50",
        "product_name": "法兰式气动球阀 DN50 (Pneumatic Flanged Ball Valve)",
        "category": "Valves",
        "material": "SUS316L",
        "spec_summary": "DN50, PN40, PTFE seat, -29~180C, ISO 5211 direct mount",
        "base_unit_price": Decimal("245.00"),
        "moq": 10,
        "stock_qty": 180,
        "lead_time_days": 10,
        "source_doc": "01_valve_sus316l_dn50.md",
    },
    {
        "sku": "SQ-VLV-304-DN80",
        "product_name": "对夹式蝶阀 DN80 (Wafer Butterfly Valve)",
        "category": "Valves",
        "material": "SUS304",
        "spec_summary": "DN80, PN16, EPDM liner, lever/gearbox actuator ready",
        "base_unit_price": Decimal("138.00"),
        "moq": 20,
        "stock_qty": 320,
        "lead_time_days": 7,
        "source_doc": "02_butterfly_valve_sus304_dn80.md",
    },
    {
        "sku": "SQ-SNS-PT100-M12",
        "product_name": "防爆铂电阻温度传感器 PT100 (Explosion-Proof RTD Sensor)",
        "category": "Sensors",
        "material": "SUS316L",
        "spec_summary": "Class A PT100, -50~400C, 4-20mA Hart, Ex d IIC T6, IP67",
        "base_unit_price": Decimal("92.00"),
        "moq": 15,
        "stock_qty": 450,
        "lead_time_days": 5,
        "source_doc": "03_rtd_sensor_pt100.md",
    },
    {
        "sku": "SQ-FST-A480-M16",
        "product_name": "高强度外六角螺栓组 M16x80 (Heavy Hex Bolt Set)",
        "category": "Fasteners",
        "material": "A4-80",
        "spec_summary": "DIN 931 / ISO 4014, M16x80, tensile 800MPa, passivated",
        "base_unit_price": Decimal("2.80"),
        "moq": 500,
        "stock_qty": 25000,
        "lead_time_days": 3,
        "source_doc": "04_hex_bolt_a480_m16.md",
    },
    {
        "sku": "SQ-SL-FKM-120",
        "product_name": "耐高温氟橡胶骨架油封 (Viton Rotary Shaft Seal)",
        "category": "Seals",
        "material": "FKM-Viton",
        "spec_summary": "120x150x12mm, -20~230C, max 18m/s, stainless garter spring",
        "base_unit_price": Decimal("16.50"),
        "moq": 100,
        "stock_qty": 2400,
        "lead_time_days": 6,
        "source_doc": "05_oil_seal_fkm_120.md",
    },
    {
        "sku": "SQ-FLT-316L-5UM",
        "product_name": "烧结金属精密滤芯 5um (Sintered Mesh Filter Cartridge)",
        "category": "Filtration",
        "material": "SUS316L",
        "spec_summary": "OD64x508mm, 5 micron, DOE endcap, max deltaP 3.5MPa",
        "base_unit_price": Decimal("68.00"),
        "moq": 25,
        "stock_qty": 600,
        "lead_time_days": 8,
        "source_doc": "06_sintered_filter_5um.md",
    },
    # --- Complex Multi-page / Merged-Cell Native PDF Specs (7 SKUs) ---
    {
        "sku": "SQ-VLV-DUP-DN100",
        "product_name": "双相钢高压闸阀 DN100 (Duplex Steel Gate Valve)",
        "category": "Valves",
        "material": "F51-2205",
        "spec_summary": "DN100, Class 600, API 600, RTJ flange, NACE MR0175",
        "base_unit_price": Decimal("780.00"),
        "moq": 5,
        "stock_qty": 48,
        "lead_time_days": 21,
        "source_doc": "07_duplex_gate_valve_dn100.pdf",
    },
    {
        "sku": "SQ-PMP-316L-15KW",
        "product_name": "卫生级离心泵 15kW (Sanitary Centrifugal Pump)",
        "category": "Pumps",
        "material": "SUS316L",
        "spec_summary": "Flow 45m3/h, Head 38m, 3A/EHEDG, Ra<=0.4um, SiC mechanical seal",
        "base_unit_price": Decimal("1850.00"),
        "moq": 2,
        "stock_qty": 22,
        "lead_time_days": 18,
        "source_doc": "08_sanitary_pump_15kw.pdf",
    },
    {
        "sku": "SQ-SNS-PRS-40M",
        "product_name": "工业智能压力变送器 0-40MPa (Smart Pressure Transmitter)",
        "category": "Sensors",
        "material": "Hastelloy-C276",
        "spec_summary": "0-40MPa, 0.075% accuracy, Hart7/Modbus, diaphragm Hastelloy-C276",
        "base_unit_price": Decimal("410.00"),
        "moq": 10,
        "stock_qty": 140,
        "lead_time_days": 12,
        "source_doc": "09_pressure_transmitter_40mpa.pdf",
    },
    {
        "sku": "SQ-HEX-TI-25M2",
        "product_name": "钛合金板式换热器 25m2 (Titanium Plate Heat Exchanger)",
        "category": "HeatExchangers",
        "material": "Gr2-Titanium",
        "spec_summary": "25m2 area, design 1.6MPa/150C, seawater duty, EPDM-HT gasket",
        "base_unit_price": Decimal("3400.00"),
        "moq": 1,
        "stock_qty": 8,
        "lead_time_days": 28,
        "source_doc": "10_titanium_heat_exchanger.pdf",
    },
    {
        "sku": "SQ-ACT-PNEU-SR80",
        "product_name": "弹簧复位气动执行器 SR80 (Spring-Return Pneumatic Actuator)",
        "category": "Actuators",
        "material": "AL6063-T5",
        "spec_summary": "Rack&Pinion, 580Nm @ 6bar, NAMUR, SIL3, -20~80C",
        "base_unit_price": Decimal("195.00"),
        "moq": 10,
        "stock_qty": 210,
        "lead_time_days": 9,
        "source_doc": "11_pneumatic_actuator_sr80.pdf",
    },
    {
        "sku": "SQ-PIP-316L-SCH40",
        "product_name": "无缝精密仪表管 12x1.5mm (Seamless Instrumentation Tubing)",
        "category": "Piping",
        "material": "SUS316L",
        "spec_summary": "ASTM A269, OD12x1.5mm, 6m/length, bright annealed, 380bar working",
        "base_unit_price": Decimal("24.00"),
        "moq": 200,
        "stock_qty": 6000,
        "lead_time_days": 7,
        "source_doc": "12_instrumentation_tubing_sus316l.pdf",
    },
    {
        "sku": "SQ-FLG-WCB-DN150",
        "product_name": "碳钢对焊法兰组件 DN150 (Carbon Steel Weld Neck Flange Kit)",
        "category": "Piping",
        "material": "A105-WCB",
        "spec_summary": "ANSI B16.5 Class 300, DN150 RF, spiral wound gasket + B7 studs",
        "base_unit_price": Decimal("112.00"),
        "moq": 20,
        "stock_qty": 500,
        "lead_time_days": 10,
        "source_doc": "13_weld_neck_flange_dn150.pdf",
    },
    # --- Skewed & Noisy Scanned Specs (7 SKUs) ---
    {
        "sku": "SQ-VLV-INC-DN25",
        "product_name": "高温镍基合金针型阀 DN25 (Inconel 625 Needle Valve)",
        "category": "Valves",
        "material": "Inconel-625",
        "spec_summary": "DN25, 42MPa @ 550C, Grafoil packing, NPT/SW end",
        "base_unit_price": Decimal("520.00"),
        "moq": 8,
        "stock_qty": 65,
        "lead_time_days": 16,
        "source_doc": "14_inconel_needle_valve_scan.png",
    },
    {
        "sku": "SQ-SNS-FLW-DN50",
        "product_name": "电磁流量计 DN50 PTFE衬里 (Electromagnetic Flowmeter)",
        "category": "Sensors",
        "material": "PTFE-316L",
        "spec_summary": "DN50, 0.5% accuracy, 316L electrodes, RS485+4-20mA, IP68",
        "base_unit_price": Decimal("460.00"),
        "moq": 5,
        "stock_qty": 95,
        "lead_time_days": 11,
        "source_doc": "15_mag_flowmeter_scan.png",
    },
    {
        "sku": "SQ-SL-PTFE-80",
        "product_name": "弹簧蓄能聚四氟乙烯泛塞封 80mm (PTFE Spring-Energized Seal)",
        "category": "Seals",
        "material": "PTFE-Elgiloy",
        "spec_summary": "80x95x9.5mm, -196~260C cryogenic/chemical, Elgiloy V-spring",
        "base_unit_price": Decimal("34.00"),
        "moq": 50,
        "stock_qty": 1200,
        "lead_time_days": 9,
        "source_doc": "16_ptfe_energized_seal_scan.png",
    },
    {
        "sku": "SQ-FST-INC718-M20",
        "product_name": "高温合金双头螺柱 M20x120 (Inconel 718 Stud Bolt)",
        "category": "Fasteners",
        "material": "Inconel-718",
        "spec_summary": "ASTM B637, M20x120 + 2 heavy hex nuts, 650C turbine service",
        "base_unit_price": Decimal("28.50"),
        "moq": 100,
        "stock_qty": 1800,
        "lead_time_days": 14,
        "source_doc": "17_inconel_stud_bolt_scan.png",
    },
    {
        "sku": "SQ-HYD-CLD-63",
        "product_name": "高压重载液压油缸 63/36-400 (Heavy Duty Hydraulic Cylinder)",
        "category": "Hydraulics",
        "material": "42CrMo",
        "spec_summary": "Bore 63mm, Rod 36mm, Stroke 400mm, 25MPa nominal, induction hardened",
        "base_unit_price": Decimal("640.00"),
        "moq": 4,
        "stock_qty": 40,
        "lead_time_days": 15,
        "source_doc": "18_hydraulic_cylinder_scan.png",
    },
    {
        "sku": "SQ-CMP-2205-CLAMP",
        "product_name": "海洋级双相钢管夹组件 (Offshore Duplex Pipe Clamp)",
        "category": "Piping",
        "material": "F51-2205",
        "spec_summary": "OD88.9mm, PA12 elastomer insert, UV & salt spray 3000h",
        "base_unit_price": Decimal("45.00"),
        "moq": 50,
        "stock_qty": 900,
        "lead_time_days": 8,
        "source_doc": "19_offshore_pipe_clamp_scan.png",
    },
    {
        "sku": "SQ-VLV-SAF-DN40",
        "product_name": "弹簧微启式安全阀 DN40 (Spring Loaded Safety Relief Valve)",
        "category": "Valves",
        "material": "SUS316L",
        "spec_summary": "DN40x65, set pressure 1.6-4.0MPa, ASME Sec VIII certified, Stellite trim",
        "base_unit_price": Decimal("590.00"),
        "moq": 5,
        "stock_qty": 55,
        "lead_time_days": 14,
        "source_doc": "20_safety_relief_valve_scan.png",
    },
]

# Standard tiered discount brackets scaled cleanly relative to each product's MOQ.
def _build_tiers_for_sku(sku: str, moq: int) -> list[dict[str, Any]]:
    t1_end = moq * 5 - 1
    t2_start = moq * 5
    t2_end = moq * 20 - 1
    t3_start = moq * 20
    return [
        {
            "sku": sku,
            "min_qty": moq,
            "max_qty": t1_end,
            "discount_rate": Decimal("0.0000"),
            "description": f"Standard MOQ tier ({moq}-{t1_end} pcs): 0% discount",
        },
        {
            "sku": sku,
            "min_qty": t2_start,
            "max_qty": t2_end,
            "discount_rate": Decimal("0.0500"),
            "description": f"Mid-volume tier ({t2_start}-{t2_end} pcs): 5% discount",
        },
        {
            "sku": sku,
            "min_qty": t3_start,
            "max_qty": None,
            "discount_rate": Decimal("0.1000"),
            "description": f"Bulk tier (>={t3_start} pcs): 10% discount",
        },
    ]


_ENGINE_CACHE: dict[str, Engine] = {}


def get_engine(database_url: str | None = None) -> Engine:
    """Create or return cached SQLAlchemy Engine."""
    url = database_url or get_settings().database_url
    if url not in _ENGINE_CACHE:
        if url.startswith("sqlite:///"):
            db_path = url.removeprefix("sqlite:///")
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(
                url,
                connect_args={"check_same_thread": False, "timeout": 30},
                pool_pre_ping=True,
            )

            @event.listens_for(engine, "connect")
            def _set_sqlite_pragma(dbapi_connection: Any, connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                cursor.close()

            _ENGINE_CACHE[url] = engine
        else:
            _ENGINE_CACHE[url] = create_engine(url, pool_pre_ping=True)
    return _ENGINE_CACHE[url]


@contextmanager
def get_db_session(database_url: str | None = None) -> Iterator[Session]:
    """Yield a transactional SQLAlchemy session."""
    engine = get_engine(database_url)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(database_url: str | None = None) -> None:
    """Create tables if they do not exist and seed initial catalog idempotently."""
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    with get_db_session(database_url) as session:
        seed_default_catalog(session)


def seed_default_catalog(session: Session) -> None:
    """Idempotently populate the 20 SKUs, tier discounts, and sample historical quotes."""
    existing_skus = set(session.scalars(select(Product.sku)).all())
    for item in DEFAULT_PRODUCTS:
        if item["sku"] in existing_skus:
            continue
        product = Product(**item)
        session.add(product)
        for tier_data in _build_tiers_for_sku(item["sku"], item["moq"]):
            session.add(TierDiscount(**tier_data))

    existing_quote = session.scalar(
        select(QuoteRecord.quote_no).where(QuoteRecord.quote_no == "Q-2026-0001")
    )
    if not existing_quote:
        session.add(
            QuoteRecord(
                quote_no="Q-2026-0001",
                customer_inquiry="采购 60 台 SUS316L DN50 法兰气动球阀，FOB Shanghai",
                sku="SQ-VLV-316L-DN50",
                quantity=60,
                trade_term="FOB",
                target_port="Shanghai",
                unit_price=Decimal("245.00"),
                discount_rate=Decimal("0.0500"),
                freight_factor=Decimal("1.0300"),
                total_price=Decimal("14383.95"),
                currency="USD",
                status="quoted",
                warnings_json="[]",
                citations_json=json.dumps(
                    [{"source": "01_valve_sus316l_dn50.md", "page": 1}],
                    ensure_ascii=False,
                ),
                trace_json=json.dumps(
                    ["search_spec_docs", "query_sku_info", "calculate_quotation"]
                ),
            )
        )
