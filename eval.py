import time
import httpx

BASE_URL = "http://127.0.0.1:8000"


def build_minimal_pdf(lines: list[str]) -> bytes:
    """Builds a valid multi-line single-page PDF in pure Python for reproducible testing."""
    ops = ["BT", "/F1 12 Tf", "50 750 Td"]
    for idx, line in enumerate(lines):
        safe_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            ops.append("0 -20 Td")
        ops.append(f"({safe_line}) Tj")
    ops.append("ET")
    stream = " ".join(ops).encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(pdf)


def run_eval():
    client = httpx.Client(base_url=BASE_URL, timeout=60.0)

    # 0. Verify API & Database Health
    health = client.get("/health")
    assert health.status_code == 200, f"Health check failed: {health.text}"
    print(f"[OK] Health Check: {health.json()}\n")

    # 1. Reset Test Tenants for Clean Reproducibility
    client.delete("/tenants/acme_corp")
    client.delete("/tenants/globex_inc")

    # 2. Ingest Two Isolated Tenant Knowledge Bases
    acme_pdf = build_minimal_pdf([
        "Acme Corp Policy: Customers receive a full refund within 14 days.",
        "Enterprise order INV-9042-X totals $4,800 for 20 seats.",
    ])
    globex_pdf = build_minimal_pdf([
        "Globex Inc Policy: All hardware includes a 30-day replacement warranty.",
    ])

    r1 = client.post(
        "/ingest-pdf",
        data={"tenant_id": "acme_corp"},
        files={"file": ("acme_policy.pdf", acme_pdf, "application/pdf")},
    )
    assert r1.status_code == 200, f"Acme ingest failed: {r1.text}"

    r2 = client.post(
        "/ingest-pdf",
        data={"tenant_id": "globex_inc"},
        files={"file": ("globex_policy.pdf", globex_pdf, "application/pdf")},
    )
    assert r2.status_code == 200, f"Globex ingest failed: {r2.text}"

    # 3. Define Deterministic Evaluation Suite
    test_cases = [
        {
            "name": "1. Semantic Retrieval (Meaning Match)",
            "tenant_id": "acme_corp",
            "question": "Can I get my money back after buying?",
            "expect_answerable": True,
            "must_contain": "14",
        },
        {
            "name": "2. Hybrid Keyword Search (Exact ID)",
            "tenant_id": "acme_corp",
            "question": "What are the details for INV-9042-X?",
            "expect_answerable": True,
            "must_contain": "4,800",
        },
        {
            "name": "3. Cross-Tenant Leak Trap",
            "tenant_id": "globex_inc",
            "question": "What are the details for INV-9042-X?",
            "expect_answerable": False,
            "must_contain": None,
        },
        {
            "name": "4. Out-of-Context Hallucination Trap",
            "tenant_id": "acme_corp",
            "question": "Who is the CEO of Mars?",
            "expect_answerable": False,
            "must_contain": None,
        },
        {
            "name": "5. Unknown Tenant Isolation",
            "tenant_id": "unknown_org",
            "question": "What is the refund policy?",
            "expect_answerable": False,
            "must_contain": None,
        },
    ]

    passed = 0
    latencies = []

    print(f"{'TEST CASE':<40} | {'STATUS':<6} | {'LATENCY':<9} | DETAILS")
    print("-" * 95)

    for tc in test_cases:
        start = time.perf_counter()
        res = client.post(
            "/ask",
            json={"tenant_id": tc["tenant_id"], "question": tc["question"], "top_k": 3},
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        data = res.json()
        answerable_ok = data["is_answerable"] == tc["expect_answerable"]
        keyword_ok = (
            True
            if tc["must_contain"] is None
            else tc["must_contain"].lower() in data["answer"].lower()
        )

        is_pass = res.status_code == 200 and answerable_ok and keyword_ok
        if is_pass:
            passed += 1

        status_str = "PASS" if is_pass else "FAIL"
        detail = f"answerable={data['is_answerable']} | cite={data['cited_source']}"
        print(f"{tc['name']:<40} | {status_str:<6} | {elapsed_ms:>6.0f} ms | {detail}")
        if not is_pass:
            print(f"   -> DEBUG ANSWER: {data['answer']}")

    accuracy = (passed / len(test_cases)) * 100
    avg_latency = sum(latencies) / len(latencies)
    print("-" * 95)
    print(f"FINAL SCORE: {passed}/{len(test_cases)} Passed ({accuracy:.1f}% Accuracy) | Avg Latency: {avg_latency:.0f} ms")


if __name__ == "__main__":
    run_eval()

