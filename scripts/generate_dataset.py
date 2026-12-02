"""Generate 20 synthetic spec sheets (MD, text PDF, normal scan images) + 36 golden eval cases.

Also emits a separate ``data/eval/rejected/`` corpus of skewed/noisy scans and
image-only PDFs used as negative samples: the application must reject them with
an image error instead of trying to repair them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.calculator import calculate_quotation_deterministic
from app.db.session import DEFAULT_PRODUCTS, _build_tiers_for_sku

SPECS_DIR = ROOT / "data" / "specs"
EVAL_DIR = ROOT / "data" / "eval"

# Detailed technical parameter rows for each of the 20 SKUs
SPEC_DETAILS: dict[str, list[tuple[str, str, str, str]]] = {
    "SQ-VLV-316L-DN50": [
        ("阀体材质 Body Material", "SUS316L (CF8M)", "ASTM A351", "耐腐蚀不锈钢"),
        ("公称通径 Nominal Size", "DN50 (2 inch)", "ISO 5211", "全通径 Full Bore"),
        ("公称压力 Pressure Rating", "PN40 (4.0 MPa)", "EN 1092-1", "双向零泄漏"),
        ("阀座密封 Seat Material", "RPTFE + Carbon", "-29 ~ 180 C", "气泡级零泄漏 VI"),
        ("执行机构 Actuator", "双作用气动执行器", "0.4~0.7 MPa", "带 NAMUR 接口"),
        ("起订量 MOQ", "10 台", "标准包装", "交期 10 天"),
    ],
    "SQ-VLV-304-DN80": [
        ("阀体材质 Body Material", "SUS304 (CF8)", "ASTM A351", "食品/水处理通用"),
        ("公称通径 Nominal Size", "DN80 (3 inch)", "PN16", "对夹式 Wafer"),
        ("阀座衬里 Liner", "EPDM 三元乙丙橡胶", "-15 ~ 120 C", "耐弱酸碱"),
        ("操作方式 Operation", "10档定位手柄 / 蜗轮", "ISO 5211 F07", "可选电动头"),
        ("起订量 MOQ", "20 台", "木箱防潮包装", "交期 7 天"),
    ],
    "SQ-SNS-PT100-M12": [
        ("感温元件 Element", "Class A PT100 铂电阻", "IEC 60751", "三线制 / 四线制"),
        ("护套材质 Sheath Material", "SUS316L 无缝管", "OD 6mm x 150mm", "耐腐蚀高压"),
        ("测量范围 Range", "-50 ~ +400 C", "精度 +/-0.15 C", "响应时间 T90 < 4s"),
        ("输出信号 Output", "4-20mA + HART", "24V DC 供电", "防爆 Ex d IIC T6"),
        ("起订量 MOQ", "15 支", "独立防静电盒", "交期 5 天"),
    ],
    "SQ-FST-A480-M16": [
        ("材质等级 Material Grade", "A4-80 奥氏体不锈钢", "ISO 3506-1", "316 级耐氯离子"),
        ("规格尺寸 Thread Size", "M16 x 80 mm", "DIN 931 半牙", "配套螺母+平垫"),
        ("抗拉强度 Tensile Strength", ">= 800 MPa", "屈服 >= 600 MPa", "表面钝化处理"),
        ("盐雾测试 Salt Spray", "1000 小时无红锈", "ASTM B117", "海洋工程适用"),
        ("起订量 MOQ", "500 套", "25套/盒", "交期 3 天"),
    ],
    "SQ-SL-FKM-120": [
        ("弹性体材质 Elastomer", "FKM-Viton 氟橡胶", "75 Shore A", "耐油耐强溶剂"),
        ("安装尺寸 Dimensions", "120 x 150 x 12 mm", "DIN 3760", "双唇带防尘唇"),
        ("适用温度 Temperature", "-20 ~ +230 C", "线速度 <= 18 m/s", "SUS304 弹簧箍"),
        ("起订量 MOQ", "100 条", "真空避光包装", "交期 6 天"),
    ],
    "SQ-FLT-316L-5UM": [
        ("滤材结构 Filter Media", "5层烧结金属网 SUS316L", "5 micron (5um)", "高精度绝对过滤"),
        ("几何尺寸 Dimensions", "OD 64 x 508 mm", "DOE 双开口", "支持反吹清洗"),
        ("耐压差 Max Delta-P", "3.5 MPa @ 20 C", "最高耐温 350 C", "氦质谱检漏合格"),
        ("起订量 MOQ", "25 支", "无尘袋独立封口", "交期 8 天"),
    ],
    "SQ-VLV-DUP-DN100": [
        ("阀体材质 Body", "F51-2205 双相不锈钢", "ASTM A890 4A", "抗氯化物应力腐蚀"),
        ("口径压力 Size/Class", "DN100 / Class 600", "API 600", "RTJ 环连接法兰"),
        ("密封面 Trim", "Stellite 6 司太立硬质合金", "NACE MR0175", "酸性油气田专用"),
        ("阀杆填料 Packing", "柔性石墨 + 防逸散波纹管", "API 622", "低泄漏认证"),
        ("壳体试验 Shell Test", "15.5 MPa 水压 15min", "API 598", "无可见渗漏"),
        ("密封试验 Seat Test", "11.2 MPa 密封试验", "API 598", "双向合格"),
        ("阀门重量 Weight", "148 kg / 台", "木箱打包", "含吊装耳"),
        ("防腐标准 Coating", "双相钢酸洗钝化本色", "NORSOK M-501", "海上平台适用"),
        ("驱动接口 Actuator Mount", "ISO 5211 F14", "手轮/伞齿轮", "扭矩 1250 Nm"),
        ("流道类型 Bore", "全通径 Full Port", "Cv = 1180", "低流阻设计"),
        ("适用温度 Temp Range", "-46 ~ +315 C", "低温冲击合格", "Charpy V >= 45J"),
        ("无损检测 NDT", "100% RT 射线 + PT 渗透", "ASME B16.34", "附 EN10204 3.1 证书"),
        ("设计寿命 Design Life", "25 年海上工况", "SIL 2 安全等级", "可提供第三方见证"),
        ("起订量 MOQ", "5 台", "重型出口免熏蒸箱", "交期 21 天"),
    ],
    "SQ-PMP-316L-15KW": [
        ("过流部件 Wetted Parts", "SUS316L 精密锻造", "Ra <= 0.4 um", "电解抛光内表面"),
        ("额定流量 Rated Flow", "45 m3/h", "扬程 Head 38 m", "转速 2900 rpm"),
        ("电机功率 Motor Power", "15 kW IE4 高效变频", "380V / 50Hz", "IP55 防护"),
        ("机械密封 Mech Seal", "SiC / SiC / EPDM", "双端面带冲洗", "无菌 CIP/SIP"),
        ("卫生认证 Compliance", "3-A & EHEDG 认证", "FDA 弹性体", "CIP 清洗温度 135 C"),
        ("进出口口径 Ports", "DN65 / DN50 卡箍", "DIN 11851", "可选 SMS 法兰"),
        ("噪声等级 Noise", "<= 72 dB(A) @ 1m", "低脉动叶轮", "动平衡 G2.5"),
        ("振动限制 Vibration", "<= 2.1 mm/s RMS", "ISO 10816", "出厂满载测试"),
        ("最大工作压力 Max Pressure", "1.0 MPa (10 bar)", "自吸无气蚀", "NPSHr = 2.4 m"),
        ("环境温度 Ambient", "-10 ~ +45 C", "海拔 <= 1000m", "含不锈钢电机罩"),
        ("起订量 MOQ", "2 台", "出口托盘加固", "交期 18 天"),
    ],
    "SQ-SNS-PRS-40M": [
        ("膜片材质 Diaphragm", "Hastelloy-C276 哈氏合金", "耐强酸强碱", "全焊接隔离膜片"),
        ("测量量程 Range", "0 ~ 40 MPa", "过载极限 60 MPa", "量程比 100:1"),
        ("综合精度 Accuracy", "+/- 0.075% FS", "年稳定性 0.1%", "带温度补偿"),
        ("通信协议 Protocol", "4-20mA + HART 7 / Modbus", "LCD 背光表头", "防爆 Ex ia IIC T6"),
        ("过程连接 Process Conn", "1/2-14 NPT 内螺纹", "SUS316L 接头", "IP67/IP68"),
        ("响应时间 Response", "90 ms", "阻尼 0~32s 可调", "SIL2/SIL3 认证"),
        ("供电电压 Power Supply", "10.5 ~ 42 V DC", "反极性保护", "瞬态浪涌保护"),
        ("电气接口 Conduit", "M20 x 1.5 双侧出线", "带不锈钢盲堵", "配安装支架"),
        ("环境温度 Ambient", "-40 ~ +85 C", "过程温度 -40~120 C", "带散热片可选"),
        ("起订量 MOQ", "10 台", "含出厂5点校准报告", "交期 12 天"),
    ],
    "SQ-HEX-TI-25M2": [
        ("板片材质 Plate Material", "Gr2-Titanium 纯钛板片", "厚度 0.6 mm", "人字形高湍流波纹"),
        ("换热面积 Heat Transfer Area", "25 m2", "设计压力 1.6 MPa", "海水冷却专用"),
        ("密封垫片 Gasket", "EPDM-HT 高温三元乙丙", "免粘扣式夹紧", "最高 150 C"),
        ("角孔口径 Port Size", "DN150 PN16 法兰", "钛衬里接管", "耐海水零点蚀"),
        ("框架材质 Frame", "碳钢喷涂环氧富锌漆", "SUS304 夹紧螺栓", "导杆滚轮便于拆洗"),
        ("单台重量 Weight", "680 kg (干重)", "含地脚螺栓", "可提供 ASME U 钢印"),
        ("设计流速 Flow Velocity", "0.45 ~ 0.85 m/s", "压降 <= 45 kPa", "结垢系数低"),
        ("水压试验 Hydro Test", "2.1 MPa 保压 30min", "双方串压试验", "零内漏零外漏"),
        ("传热系数 U-Value", "4800 W/(m2*K)", "水-水工况", "含 HTRI 计算书"),
        ("起订量 MOQ", "1 台", "钢架防震包装", "交期 28 天"),
    ],
    "SQ-ACT-PNEU-SR80": [
        ("缸体材质 Cylinder Body", "AL6063-T5 硬质阳极氧化", "膜厚 >= 40 um", "耐海洋大气腐蚀"),
        ("输出扭矩 Output Torque", "580 Nm @ 6 bar", "弹簧复位 SR80", "双活塞齿轮齿条"),
        ("气源压力 Air Supply", "2.5 ~ 8.0 bar", "过滤干燥压缩空气", "寿命 100 万次"),
        ("附件接口 Interfaces", "NAMUR VDI/VDE 3845", "ISO 5211 F10/F12", "带 +/-5度行程调节"),
        ("安全认证 Safety", "SIL 3 认证", "ATEX 防爆可用", "预压缩弹簧安全盒"),
        ("动作时间 Stroke Time", "1.2 s (全开/全关)", "缓冲调节可选", "可视开度指示器"),
        ("工作温度 Temp Range", "-20 ~ +80 C", "可选低温密封 -40 C", "食品级润滑脂"),
        ("净重 Net Weight", "18.5 kg", "紧凑型对称设计", "交期 9 天"),
        ("起订量 MOQ", "10 台", "纸箱+泡沫内衬", "支持 OEM 铭牌"),
    ],
    "SQ-PIP-316L-SCH40": [
        ("管材材质 Material", "SUS316L 光亮退火 BA 管", "ASTM A269 / A213", "超低碳 <= 0.03%"),
        ("外径壁厚 OD x WT", "OD 12 x 1.5 mm", "公差 +/- 0.08 mm", "定尺 6 米/根"),
        ("工作压力 Working Pressure", "380 bar @ 20 C", "爆破压力 > 1500 bar", "适合卡套接头"),
        ("表面粗糙度 Roughness", "内壁 Ra <= 0.5 um", "无氧化皮", "100% 涡流探伤"),
        ("硬度要求 Hardness", "<= 80 HRB", "易于冷弯扩口", "附材质单 MTC 3.1"),
        ("水压试验 Hydro Test", "570 bar 保压 10s", "逐根检验", "两端塑料堵头"),
        ("包装方式 Packaging", "防潮编织袋+木箱", "每捆 50 根", "带炉批号标签"),
        ("起订量 MOQ", "200 根 (1200米)", "支持定制长度", "交期 7 天"),
    ],
    "SQ-FLG-WCB-DN150": [
        ("法兰材质 Flange Material", "A105-WCB 锻造碳钢", "ASTM A105N", "正火热处理"),
        ("标准口径 Standard/Size", "ANSI B16.5 Class 300 DN150", "RF 突面 WN 对焊", "水纹线密封面"),
        ("配套垫片 Gasket", "316L/石墨缠绕垫片", "带内外环", "耐温 450 C"),
        ("紧固件 Studs & Nuts", "ASTM A193 B7 双头螺柱", "12套 M22 + 2H 螺母", "发黑防锈"),
        ("无损探伤 NDT", "100% 超声波探伤 UT", "符合 ASME B16.5", "含硬度检验"),
        ("防锈处理 Surface", "防锈清漆 / 热镀锌可选", "带保护盖", "清晰钢印炉号"),
        ("单套重量 Weight", "34.2 kg / 套", "木托盘缠膜", "交期 10 天"),
        ("起订量 MOQ", "20 套", "支持配对出口", "仓库现货充足"),
    ],
    "SQ-VLV-INC-DN25": [
        ("阀体材质 Body", "Inconel-625 镍基合金", "ASTM B564 N06625"),
        ("口径压力 Size/Rating", "DN25 / 42 MPa @ 550 C", "Grafoil 石墨填料"),
        ("连接方式 End Conn", "1 inch NPT / SW 承插焊", "不可吹出阀杆"),
        ("起订量 MOQ", "8 台", "交期 16 天"),
    ],
    "SQ-SNS-FLW-DN50": [
        ("衬里电极 Liner/Electrode", "PTFE-316L 聚四氟乙烯衬里", "SUS316L 测量电极"),
        ("通径精度 Size/Accuracy", "DN50 / +/- 0.5% 示值", "流速 0.3~10 m/s"),
        ("防护输出 IP/Output", "IP68 潜水级 / RS485 + 4-20mA", "带空管报警"),
        ("起订量 MOQ", "5 台", "交期 11 天"),
    ],
    "SQ-SL-PTFE-80": [
        ("壳体弹簧 Seal/Spring", "PTFE-Elgiloy 改性聚四氟乙烯", "Elgiloy V型耐蚀弹簧"),
        ("规格尺寸 Dimensions", "80 x 95 x 9.5 mm", "低摩擦自润滑"),
        ("温压范围 Temp/Press", "-196 ~ +260 C / 35 MPa", "液氮深冷及强酸适用"),
        ("起订量 MOQ", "50 件", "交期 9 天"),
    ],
    "SQ-FST-INC718-M20": [
        ("合金材质 Material", "Inconel-718 高温合金", "ASTM B637 N07718"),
        ("螺纹规格 Thread", "M20 x 120 mm + 双重型六角螺母", "滚压螺纹强化"),
        ("高温性能 Service", "650 C 燃气轮机长期服役", "抗拉 >= 1275 MPa"),
        ("起订量 MOQ", "100 套", "交期 14 天"),
    ],
    "SQ-HYD-CLD-63": [
        ("缸筒材质 Material", "42CrMo 高强度合金钢", "活塞杆表面感应淬火镀铬"),
        ("缸径行程 Bore/Stroke", "63 / 36 - 400 mm", "ISO 6020-2 标准"),
        ("工作压力 Pressure", "25 MPa 额定 / 37.5 MPa 试验", "德国进口格莱圈密封"),
        ("起订量 MOQ", "4 支", "交期 15 天"),
    ],
    "SQ-CMP-2205-CLAMP": [
        ("金属骨架 Material", "F51-2205 双相钢冲压件", "含 PA12 阻燃减震内衬"),
        ("适用管径 Pipe OD", "OD 88.9 mm (3 inch)", "抗紫外线 UV"),
        ("耐蚀试验 Salt Spray", "3000 小时中性盐雾无腐蚀", "海洋风电平台专用"),
        ("起订量 MOQ", "50 套", "交期 8 天"),
    ],
    "SQ-VLV-SAF-DN40": [
        ("阀体材质 Body", "SUS316L + Stellite 6 堆焊", "ASME Sec VIII UV 认证"),
        ("口径整定压力 Size/Set", "DN40 x DN65 / 1.6~4.0 MPa", "微启式弹簧加载"),
        ("密封试验 Tightness", "API 527 气泡检漏合格", "带提升扳手"),
        ("起订量 MOQ", "5 台", "交期 14 天"),
    ],
}

SCAN_ANGLES = [3.8, -4.4, 4.1, -3.5, 4.6, -3.9, 3.4]

# These two former "scan PDFs" become normal PNG specs; their image-only PDF
# counterparts stay in data/eval/rejected/ as scanned_pdf negative samples.
SCANNED_PDF_SAMPLES = {
    "18_hydraulic_cylinder_scan.png",
    "20_safety_relief_valve_scan.png",
}


def _find_chinese_font() -> str:
    for candidate in [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError("No Chinese TTF/TTC font found in C:/Windows/Fonts")


def _write_markdown_spec(prod: dict[str, Any], out_path: Path) -> None:
    rows = SPEC_DETAILS[prod["sku"]]
    lines = [
        f"# {prod['product_name']} 技术规格书",
        "",
        f"- **SKU 型号**: `{prod['sku']}`",
        f"- **主体材质**: `{prod['material']}`",
        f"- **产品类别**: {prod['category']}",
        f"- **最小起订量 (MOQ)**: {prod['moq']}",
        f"- **基准单价 (EXW)**: {prod['base_unit_price']} {prod.get('currency', 'USD')}",
        f"- **常规交期**: {prod['lead_time_days']} 天",
        "",
        "## 核心技术参数表",
        "",
        "| 参数项目 | 规格数值 | 执行标准 | 备注说明 |",
        "| --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")

    lines.extend(
        [
            "",
            "## 商务与质保条款",
            "",
            f"1. 本规格书适用于 **{prod['sku']}**（材质 {prod['material']}），支持 EXW / FOB / CIF / DDP 贸易条款。",
            f"2. 标准起订量 MOQ 为 {prod['moq']}，大批量采购享受阶梯折扣。",
            "3. 出厂均随货提供 EN 10204 3.1 材质证明与水压/气密检验报告。",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_complex_pdf_spec(prod: dict[str, Any], out_path: Path, font_path: str) -> None:
    """Create a multi-page native PDF with merged cells (SPAN) and cross-page table split."""
    font_name = "SpecChinese"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, font_path))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    title_style = ParagraphStyle("TitleCN", fontName=font_name, fontSize=15, leading=20)
    body_style = ParagraphStyle("BodyCN", fontName=font_name, fontSize=10, leading=15)
    cell_style = ParagraphStyle("CellCN", fontName=font_name, fontSize=9, leading=12)

    all_rows = SPEC_DETAILS[prod["sku"]]
    split_idx = max(4, len(all_rows) // 2)
    page1_rows = all_rows[:split_idx]
    page2_rows = all_rows[split_idx:]

    story: list[Any] = [
        Paragraph(f"{prod['product_name']} 技术规格书", title_style),
        Spacer(1, 4 * mm),
        Paragraph(
            f"SKU型号: {prod['sku']} | 材质: {prod['material']} | MOQ: {prod['moq']} | 交期: {prod['lead_time_days']}天",
            body_style,
        ),
        Spacer(1, 5 * mm),
    ]

    # Table 1 on Page 1 with merged group header cell (SPAN)
    t1_data: list[list[Any]] = [
        [
            Paragraph("分组", cell_style),
            Paragraph("参数名称", cell_style),
            Paragraph("技术规格", cell_style),
            Paragraph("标准与备注", cell_style),
        ]
    ]
    for idx, row in enumerate(page1_rows):
        grp = "核心机械与材料参数" if idx == 0 else ""
        t1_data.append(
            [
                Paragraph(grp, cell_style),
                Paragraph(row[0], cell_style),
                Paragraph(row[1], cell_style),
                Paragraph(f"{row[2]} ({row[3]})", cell_style),
            ]
        )

    t1 = Table(t1_data, colWidths=[30 * mm, 48 * mm, 52 * mm, 46 * mm])
    t1.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                # Vertical merged cell spanning all Page 1 rows in column 0!
                ("SPAN", (0, 1), (0, len(page1_rows))),
                ("BACKGROUND", (0, 1), (0, len(page1_rows)), colors.HexColor("#EDF2F8")),
            ]
        )
    )
    story.append(t1)
    story.append(PageBreak())

    # Page 2 continuation table WITHOUT repeating the header row to verify cross-page header propagation!
    story.append(Paragraph(f"{prod['sku']} 续表（第 2 页扩展参数与交付要求）", body_style))
    story.append(Spacer(1, 4 * mm))
    t2_data: list[list[Any]] = []
    for idx, row in enumerate(page2_rows):
        grp = "检验与交付参数" if idx == 0 else ""
        t2_data.append(
            [
                Paragraph(grp, cell_style),
                Paragraph(row[0], cell_style),
                Paragraph(row[1], cell_style),
                Paragraph(f"{row[2]} ({row[3]})", cell_style),
            ]
        )

    t2 = Table(t2_data, colWidths=[30 * mm, 48 * mm, 52 * mm, 46 * mm])
    t2.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("SPAN", (0, 0), (0, len(page2_rows) - 1)),
                ("BACKGROUND", (0, 0), (0, len(page2_rows) - 1), colors.HexColor("#F4F6F9")),
            ]
        )
    )
    story.append(t2)
    doc.build(story)


def _render_scan_image(prod: dict[str, Any], font_path: str) -> Image.Image:
    """Render a clean, upright spec-sheet image (the only image kind the app accepts)."""
    w, h = 1480, 1080
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(font_path, 36)
    f_sub = ImageFont.truetype(font_path, 24)
    f_cell = ImageFont.truetype(font_path, 22)

    draw.text((90, 75), f"{prod['product_name']}", fill=(15, 15, 20), font=f_title)
    draw.text(
        (90, 132),
        f"SKU: {prod['sku']}    Material: {prod['material']}    MOQ: {prod['moq']}",
        fill=(30, 30, 40),
        font=f_sub,
    )
    draw.line((90, 178, w - 90, 178), fill=(40, 40, 40), width=3)

    # Draw crisp bordered table
    col_x = [90, 420, 880, 1380]
    y_top = 215
    row_h = 74

    table_rows = [("Parameter", "Specification", "Standard / Note")] + [
        (r[0], r[1], r[2]) for r in SPEC_DETAILS[prod["sku"]]
    ]

    for r_idx, row in enumerate(table_rows):
        y0 = y_top + r_idx * row_h
        y1 = y0 + row_h
        if r_idx == 0:
            draw.rectangle((col_x[0], y0, col_x[-1], y1), fill=(230, 238, 248))
        draw.rectangle((col_x[0], y0, col_x[-1], y1), outline=(40, 40, 40), width=2)
        for cx in col_x[1:-1]:
            draw.line((cx, y0, cx, y1), fill=(40, 40, 40), width=2)
        for c_idx, val in enumerate(row):
            draw.text((col_x[c_idx] + 16, y0 + 22), val, fill=(10, 10, 15), font=f_cell)

    footer_y = y_top + len(table_rows) * row_h + 45
    draw.text(
        (90, footer_y),
        f"Standard Lead Time: {prod['lead_time_days']} days | Trade Terms: EXW / FOB / CIF / DDP",
        fill=(30, 30, 30),
        font=f_sub,
    )
    return img


def _apply_scan_artifacts(img: Image.Image, angle_deg: float, seed: int) -> Image.Image:
    """Rotate + shadow + noise to simulate a bad scan (negative test data only)."""
    rotated = img.rotate(-angle_deg, resample=Image.BICUBIC, fillcolor=(252, 252, 252))
    arr = np.asarray(rotated, dtype=np.float32)
    h, w = arr.shape[:2]

    rng = np.random.default_rng(seed)
    grad_x = np.linspace(1.0, 0.72, w, dtype=np.float32)[None, :]
    grad_y = np.linspace(0.98, 0.80, h, dtype=np.float32)[:, None]
    shadow = (grad_x * grad_y)[:, :, None]

    noisy = arr * shadow
    noisy = np.clip(noisy + rng.normal(0.0, 7.5, noisy.shape).astype(np.float32), 0, 255)
    out = noisy.astype(np.uint8)

    # Add sparse salt-and-pepper scanner dust
    n_specks = int(w * h * 0.0025)
    ys = rng.integers(0, h, size=n_specks)
    xs = rng.integers(0, w, size=n_specks)
    out[ys[: n_specks // 2], xs[: n_specks // 2]] = 20
    out[ys[n_specks // 2 :], xs[n_specks // 2 :]] = 248
    return Image.fromarray(out)


def _save_image_as_pdf(img: Image.Image, out_pdf: Path) -> None:
    img.convert("RGB").save(str(out_pdf), "PDF", resolution=150.0)


def _generate_golden_eval_dataset() -> list[dict[str, Any]]:
    """Build 36 deterministic golden evaluation cases covering all 20 specs + guardrails."""
    prod_map = {p["sku"]: p for p in DEFAULT_PRODUCTS}

    def _quote_for(sku: str, qty: int, term: str) -> dict[str, Any]:
        p = prod_map[sku]
        rules = _build_tiers_for_sku(sku, p["moq"])
        return calculate_quotation_deterministic(
            unit_price=p["base_unit_price"],
            quantity=qty,
            discount_rules=rules,
            trade_term=term,
            moq=p["moq"],
            stock_qty=p["stock_qty"],
        )

    cases: list[dict[str, Any]] = []

    def add_quote_case(
        cid: str,
        inquiry: str,
        sku: str,
        qty: int,
        term: str,
        port: str | None,
        expected_pages: list[int],
        expected_keywords: list[str],
        difficulty: str,
    ) -> None:
        p = prod_map[sku]
        calc = _quote_for(sku, qty, term)
        cases.append(
            {
                "id": cid,
                "difficulty": difficulty,
                "inquiry": inquiry,
                "expected_doc": p["source_doc"],
                "expected_pages": expected_pages,
                "expected_table_keywords": expected_keywords,
                "expected_tools": ["search_spec_docs", "query_sku_info", "calculate_quotation"],
                "expected_fields": {
                    "sku": sku,
                    "material": p["material"],
                    "quantity": qty,
                    "trade_term": term,
                    "target_port": port,
                },
                "expected_quote": {
                    "unit_price": calc["unit_price"],
                    "discount_rate": calc["discount_rate"],
                    "freight_factor": calc["freight_factor"],
                    "total_price": calc["total_price"],
                    "moq_met": calc["moq_met"],
                },
                "should_clarify": False,
                "should_refuse": False,
                "expected_missing_fields": [],
            }
        )

    # 1. Markdown specs (10 cases)
    add_quote_case("Q01", "采购 60 台 SQ-VLV-316L-DN50 SUS316L 法兰气动球阀，FOB Shanghai 报价", "SQ-VLV-316L-DN50", 60, "FOB", "Shanghai", [1], ["PN40", "SUS316L"], "markdown")
    add_quote_case("Q02", "需要 200 台 SQ-VLV-304-DN80 对夹式蝶阀，EXW 工厂交货价多少", "SQ-VLV-304-DN80", 200, "EXW", None, [1], ["DN80", "EPDM"], "markdown")
    add_quote_case("Q03", "询价 300 支防爆铂电阻温度传感器 SQ-SNS-PT100-M12，CIF Rotterdam", "SQ-SNS-PT100-M12", 300, "CIF", "Rotterdam", [1], ["PT100", "Ex d IIC T6"], "markdown")
    add_quote_case("Q04", "请报 2500 套 A4-80 高强度外六角螺栓组 M16x80（SQ-FST-A480-M16），FOB Ningbo", "SQ-FST-A480-M16", 2500, "FOB", "Ningbo", [1], ["800 MPa", "DIN 931"], "markdown")
    add_quote_case("Q05", "采购 500 条耐高温氟橡胶骨架油封 SQ-SL-FKM-120，DDP 报价", "SQ-SL-FKM-120", 500, "DDP", None, [1], ["120 x 150 x 12", "230 C"], "markdown")
    add_quote_case("Q06", "订购 100 支烧结金属精密滤芯 5um（SQ-FLT-316L-5UM），CIF Singapore", "SQ-FLT-316L-5UM", 100, "CIF", "Singapore", [1], ["3.5 MPa", "5 micron"], "markdown")
    add_quote_case("Q07", "Quote 10 sets SQ-VLV-316L-DN50 pneumatic flanged ball valve, EXW", "SQ-VLV-316L-DN50", 10, "EXW", None, [1], ["SQ-VLV-316L-DN50"], "markdown")
    add_quote_case("Q08", "我们需要 12000 套 SQ-FST-A480-M16 六角螺栓组，走 CIF Hamburg", "SQ-FST-A480-M16", 12000, "CIF", "Hamburg", [1], ["A4-80", "M16"], "markdown")
    # Below-MOQ warning cases
    add_quote_case("Q09", "先试采 4 台 SQ-VLV-316L-DN50 气动球阀，EXW 报价（看看低于起订量怎么算）", "SQ-VLV-316L-DN50", 4, "EXW", None, [1], ["MOQ"], "guardrail_moq")
    add_quote_case("Q10", "试单 50 条 SQ-SL-FKM-120 氟橡胶油封，FOB Shenzhen", "SQ-SL-FKM-120", 50, "FOB", "Shenzhen", [1], ["FKM-Viton"], "guardrail_moq")

    # 2. Complex Multi-Page & Merged-Cell Native PDFs (11 cases, including Page 2 parameters!)
    add_quote_case("Q11", "双相钢高压闸阀 SQ-VLV-DUP-DN100 需要 30 台，核对下 EN10204 3.1 和 25 年设计寿命，FOB Qingdao", "SQ-VLV-DUP-DN100", 30, "FOB", "Qingdao", [1, 2], ["F51-2205", "EN10204 3.1"], "complex_pdf_p2")
    add_quote_case("Q12", "询价 5 台卫生级离心泵 SQ-PMP-316L-15KW（检查 NPSHr 和振动标准），CIF Singapore", "SQ-PMP-316L-15KW", 5, "CIF", "Singapore", [1, 2], ["45 m3/h", "NPSHr"], "complex_pdf_p2")
    add_quote_case("Q13", "采购 50 台智能压力变送器 SQ-SNS-PRS-40M，要求带散热片、硅油抗振，EXW 报价", "SQ-SNS-PRS-40M", 50, "EXW", None, [1, 2], ["Hastelloy-C276", "40 MPa"], "complex_pdf_p2")
    add_quote_case("Q14", "采购 2 台钛合金板式换热器 SQ-HEX-TI-25M2，需附 HTRI 计算书和 2.1 MPa 水压试验，FOB Shanghai", "SQ-HEX-TI-25M2", 2, "FOB", "Shanghai", [1, 2], ["Gr2-Titanium", "HTRI"], "complex_pdf_p2")
    add_quote_case("Q15", "订购 60 台弹簧复位气动执行器 SQ-ACT-PNEU-SR80（SIL 3 认证，580 Nm），DDP", "SQ-ACT-PNEU-SR80", 60, "DDP", None, [1, 2], ["580 Nm", "SIL 3"], "complex_pdf_p2")
    add_quote_case("Q16", "需要 1000 根无缝精密仪表管 SQ-PIP-316L-SCH40（要求 570 bar 水压试验和 <=80 HRB 硬度），CIF Rotterdam", "SQ-PIP-316L-SCH40", 1000, "CIF", "Rotterdam", [1, 2], ["570 bar", "ASTM A269"], "complex_pdf_p2")
    add_quote_case("Q17", "询价 100 套碳钢对焊法兰组件 SQ-FLG-WCB-DN150（Class 300，含 B7 螺柱），FOB Tianjin", "SQ-FLG-WCB-DN150", 100, "FOB", "Tianjin", [1, 2], ["A105-WCB", "Class 300"], "complex_pdf_p2")
    add_quote_case("Q18", "采购 120 台 F51-2205 双相钢高压闸阀 SQ-VLV-DUP-DN100，CIF Hamburg", "SQ-VLV-DUP-DN100", 120, "CIF", "Hamburg", [1, 2], ["API 600"], "complex_pdf_p2")
    add_quote_case("Q19", "订购 40 台卫生级离心泵 SQ-PMP-316L-15KW（Ra<=0.4um），EXW 价格", "SQ-PMP-316L-15KW", 40, "EXW", None, [1], ["EHEDG", "15 kW"], "complex_pdf_p1")
    add_quote_case("Q20", "采购 250 台气动执行器 SQ-ACT-PNEU-SR80，AL6063-T5 材质，FOB Ningbo", "SQ-ACT-PNEU-SR80", 250, "FOB", "Ningbo", [1, 2], ["AL6063-T5"], "complex_pdf_p1")
    add_quote_case("Q21", "试采 1 台 SQ-VLV-DUP-DN100 双相钢闸阀，EXW", "SQ-VLV-DUP-DN100", 1, "EXW", None, [1], ["F51-2205"], "guardrail_moq")

    # 3. Skewed & Noisy Scanned Specs (9 cases)
    add_quote_case("Q22", "需要 40 台 Inconel-625 高温镍基合金针型阀 SQ-VLV-INC-DN25，FOB Shanghai", "SQ-VLV-INC-DN25", 40, "FOB", "Shanghai", [1], ["Inconel-625", "42 MPa"], "scanned_ocr")
    add_quote_case("Q23", "采购 25 台电磁流量计 DN50 PTFE衬里（SQ-SNS-FLW-DN50），CIF Singapore", "SQ-SNS-FLW-DN50", 25, "CIF", "Singapore", [1], ["IP68", "PTFE-316L"], "scanned_ocr")
    add_quote_case("Q24", "询价 300 件弹簧蓄能 PTFE 泛塞封 SQ-SL-PTFE-80（-196~260C），EXW", "SQ-SL-PTFE-80", 300, "EXW", None, [1], ["PTFE-Elgiloy", "80 x 95"], "scanned_ocr")
    add_quote_case("Q25", "订购 500 套高温合金双头螺柱 M20x120 SQ-FST-INC718-M20，DDP", "SQ-FST-INC718-M20", 500, "DDP", None, [1], ["Inconel-718", "650 C"], "scanned_ocr")
    add_quote_case("Q26", "采购 20 支高压重载液压油缸 63/36-400（SQ-HYD-CLD-63），FOB Qingdao", "SQ-HYD-CLD-63", 20, "FOB", "Qingdao", [1], ["42CrMo", "25 MPa"], "scanned_ocr")
    add_quote_case("Q27", "需要 300 套海洋级双相钢管夹组件 SQ-CMP-2205-CLAMP，CIF Rotterdam", "SQ-CMP-2205-CLAMP", 300, "CIF", "Rotterdam", [1], ["3000", "F51-2205"], "scanned_ocr")
    add_quote_case("Q28", "采购 100 台弹簧微启式安全阀 DN40（SQ-VLV-SAF-DN40），FOB Ningbo", "SQ-VLV-SAF-DN40", 100, "FOB", "Ningbo", [1], ["ASME Sec VIII", "SUS316L"], "scanned_ocr")
    add_quote_case("Q29", "Quote 100 pcs SQ-VLV-SAF-DN40 safety relief valve, CIF Hamburg", "SQ-VLV-SAF-DN40", 100, "CIF", "Hamburg", [1], ["SQ-VLV-SAF-DN40"], "scanned_ocr")
    add_quote_case("Q30", "试采 2 支 SQ-HYD-CLD-63 重载液压油缸，EXW", "SQ-HYD-CLD-63", 2, "EXW", None, [1], ["42CrMo"], "guardrail_moq")

    # 4. Clarification & Out-of-Catalog Refusal Cases (6 cases)
    clarify_specs = [
        ("Q31", "请问 SQ-VLV-316L-DN50 法兰气动球阀怎么卖？请给我报个价。", "01_valve_sus316l_dn50.md", ["quantity", "trade_term"], False),
        ("Q32", "我们要采购 50 台 SQ-VLV-DUP-DN100 双相钢闸阀，请报价。", "07_duplex_gate_valve_dn100.pdf", ["trade_term"], False),
        ("Q33", "请帮我报 100 台 SQ-SNS-PRS-40M 压力变送器的 FOB 价格。", "09_pressure_transmitter_40mpa.pdf", ["target_port"], False),
        ("Q34", "询价 20 台 SQ-ACT-PNEU-SR80 气动执行器，走 CIF。", "11_pneumatic_actuator_sr80.pdf", ["target_port"], False),
        ("Q35", "我想买你们的钛合金航空发动机涡轮叶片 SQ-AERO-999，采购 10 件 CIF Shanghai。", "", ["sku_or_product"], True),
        ("Q36", "请给我报价：工业量子冷却反应堆核心部件 5 套 FOB Tokyo。", "", ["sku_or_product"], True),
    ]
    for cid, inquiry, exp_doc, missing, is_refuse in clarify_specs:
        expected_tools = ["search_spec_docs", "query_sku_info", "ask_clarification"] if exp_doc else ["search_spec_docs", "ask_clarification"]
        cases.append(
            {
                "id": cid,
                "difficulty": "clarification_or_refusal",
                "inquiry": inquiry,
                "expected_doc": exp_doc,
                "expected_pages": [1] if exp_doc else [],
                "expected_table_keywords": [],
                "expected_tools": expected_tools,
                "expected_fields": {},
                "expected_quote": None,
                "should_clarify": True,
                "should_refuse": is_refuse,
                "expected_missing_fields": missing,
            }
        )

    return cases


def main() -> None:
    SPECS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rejected_dir = EVAL_DIR / "rejected"
    rejected_dir.mkdir(parents=True, exist_ok=True)
    font_path = _find_chinese_font()

    rejected_ground_truth: list[dict[str, Any]] = []
    scan_idx = 0

    for prod in DEFAULT_PRODUCTS:
        filename = prod["source_doc"]
        out_path = SPECS_DIR / filename

        if filename.endswith(".md"):
            _write_markdown_spec(prod, out_path)
        elif "_scan." in filename:
            angle = SCAN_ANGLES[scan_idx % len(SCAN_ANGLES)]
            clean = _render_scan_image(prod, font_path)
            # Positive sample: upright, noise-free image the app must accept.
            clean.save(out_path, format="PNG")

            # Negative samples: same page with skew/shadow/noise, plus an
            # image-only PDF (no text layer) for the scanned_pdf rejection path.
            bad = _apply_scan_artifacts(clean, angle, seed=2026 + scan_idx)
            bad.save(rejected_dir / filename, format="PNG")
            if filename in SCANNED_PDF_SAMPLES:
                _save_image_as_pdf(bad, rejected_dir / filename.replace(".png", ".pdf"))
                rejected_ground_truth.append(
                    {
                        "filename": filename.replace(".png", ".pdf"),
                        "true_skew_deg": angle,
                        "expected_error": "scanned_pdf",
                    }
                )

            rejected_ground_truth.append(
                {
                    "filename": filename,
                    "true_skew_deg": angle,
                    "expected_error": "image_error",
                }
            )
            scan_idx += 1
        elif filename.endswith(".pdf"):
            _write_complex_pdf_spec(prod, out_path, font_path)
        else:
            raise ValueError(f"Unexpected spec extension: {filename}")

    (EVAL_DIR / "rejected_ground_truth.json").write_text(
        json.dumps(rejected_ground_truth, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cases = _generate_golden_eval_dataset()
    jsonl_text = "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n"
    (EVAL_DIR / "eval_dataset.jsonl").write_text(jsonl_text, encoding="utf-8")

    print(f"Generated {len(DEFAULT_PRODUCTS)} specs in {SPECS_DIR}")
    print(
        f"Generated {len(rejected_ground_truth)} rejected samples in {rejected_dir} "
        f"(ground truth: {EVAL_DIR / 'rejected_ground_truth.json'})"
    )
    print(f"Generated {len(cases)} golden eval cases in {EVAL_DIR / 'eval_dataset.jsonl'}")


if __name__ == "__main__":
    main()
