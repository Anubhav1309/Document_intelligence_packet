"""Synthetic packet corpus with ground truth for all three stages.

**Why this exists.** OpenPSS gives real scanned pages with real boundary labels, but no
document-type labels and no invoices, resumes or passports -- exactly the taxonomy the
brief's own example uses. It also gives no structure labels and no retrieval labels. So
OpenPSS can measure boundary detection and nothing else.

This module fills the gaps it cannot. Each generated document carries, by construction:

* its page range and type            -> Stage 1 boundary + classification ground truth
* its headings, tables and key/value pairs -> Stage 2 structure ground truth
* a set of (query, answer) pairs      -> Stage 3 retrieval ground truth

**What this is and is not.** These are clean born-digital renders of realistic business
documents. They test whether the *mechanisms* are correct -- does the splitter find a
boundary where one exists, does heading detection fire on a heading, does retrieval return
the page holding the answer. They say nothing about robustness to degraded scans, and
scores on them must never be quoted as "accuracy on real documents". The two corpora are
complementary and both are reported: OpenPSS for realism, this for coverage.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from .pdfgen import PdfBuilder

FIRST = ["Jane", "Mark", "Priya", "Tomas", "Aisha", "Daniel", "Elena", "Rahul",
         "Sofia", "Lukas", "Mei", "Omar"]
LAST = ["Doe", "Visser", "Sharma", "Nowak", "Haddad", "Okafor", "Rossi", "Bakker",
        "Kim", "Silva", "Novak", "Yilmaz"]
COMPANIES = ["Acme Industrial BV", "Northwind Logistics", "Vertex Analytics Ltd",
             "Brightline Medical", "Kestrel Energy", "Harbour Freight Co"]
CITIES = ["Amsterdam", "Rotterdam", "Berlin", "Lisbon", "Dublin", "Warsaw"]


@dataclass
class DocTruth:
    """Ground truth for one generated document.

    `headings` records EVERY line drawn in a heading style -- the title, a letterhead set large
    and bold, and bold run-in sub-headings -- not only the section headings a human would list in
    a table of contents. An earlier version recorded only section headings, and heading precision
    then measured 0.47 against recall 1.00: the detector was correctly finding titles and
    letterheads and being penalised for it. A precision metric is only meaningful against a
    complete reference, so completing the reference is the fix rather than relaxing the detector.
    """

    doc_type: str
    topic: str
    start_page: int
    end_page: int
    title: str
    headings: list[str] = field(default_factory=list)
    key_values: dict[str, str] = field(default_factory=dict)
    tables: list[list[list[str]]] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)   # {query, answer, page}

    def to_dict(self) -> dict:
        return {
            "doc_type": self.doc_type, "topic": self.topic,
            "start_page": self.start_page, "end_page": self.end_page,
            "n_pages": self.end_page - self.start_page + 1,
            "title": self.title, "headings": self.headings,
            "key_values": self.key_values, "tables": self.tables,
            "facts": self.facts,
        }


class PacketFactory:
    """Builds a multi-document packet and its ground truth together.

    Ground truth and rendering come from the same call, so they cannot drift apart -- the
    classic failure mode of hand-maintained fixtures.
    """

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.pdf = PdfBuilder()
        self.truth: list[DocTruth] = []

    # -- helpers ------------------------------------------------------------------
    @property
    def next_page_no(self) -> int:
        return len(self.pdf.pages) + 1

    def _name(self) -> str:
        return f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"

    def _company(self) -> str:
        return self.rng.choice(COMPANIES)

    def _money(self, lo=200, hi=9000) -> float:
        return round(self.rng.uniform(lo, hi), 2)

    # -- document generators ------------------------------------------------------
    def add_invoice(self) -> DocTruth:
        start = self.next_page_no
        num = f"{self.rng.randint(2023, 2025)}-{self.rng.randint(1000, 9999)}"
        buyer, seller = self._company(), self._company()
        items = [
            ("Consulting services", self.rng.randint(4, 40), self._money(80, 190)),
            ("On-site installation", self.rng.randint(1, 6), self._money(200, 800)),
            ("Annual support licence", 1, self._money(900, 4000)),
        ]
        rows = [["Description", "Qty", "Unit price", "Amount"]]
        subtotal = 0.0
        for desc, qty, unit in items:
            amt = round(qty * unit, 2)
            subtotal += amt
            rows.append([desc, str(qty), f"{unit:,.2f}", f"{amt:,.2f}"])
        vat = round(subtotal * 0.21, 2)
        total = round(subtotal + vat, 2)
        due = f"{self.rng.randint(1, 28)} {self.rng.choice(['March', 'June', 'October'])} 2025"
        iban = f"NL{self.rng.randint(10, 99)}BANK{self.rng.randint(10**9, 10**10 - 1)}"

        p = self.pdf.new_page()
        p.text(seller, size=16, font="bold")
        p.text(f"{self.rng.randint(1, 200)} Industrieweg, {self.rng.choice(CITIES)}", size=9)
        p.gap(8).rule()
        p.text("INVOICE", size=20, font="bold")
        p.gap(6)
        p.text(f"Invoice number: {num}", size=11)
        p.text("Invoice date: 14 January 2025", size=11)
        p.text(f"Due date: {due}", size=11)
        p.text(f"Customer reference: PO-{self.rng.randint(10000, 99999)}", size=11)
        p.gap(10)
        p.text("Bill to", size=13, font="bold")
        p.text(buyer, size=11)
        p.text(f"Attn: {self._name()}", size=11)
        p.gap(14)
        p.text("Line items", size=13, font="bold")
        p.gap(4)
        xs = [72.0, 330.0, 400.0, 480.0]
        p.columns(rows[0], xs, size=10, font="bold")
        p.rule()
        for r in rows[1:]:
            p.columns(r, xs, size=10)
        p.rule()
        p.columns(["Subtotal", "", "", f"{subtotal:,.2f}"], xs, size=10)
        p.columns(["VAT 21%", "", "", f"{vat:,.2f}"], xs, size=10)
        p.columns(["Total due EUR", "", "", f"{total:,.2f}"], xs, size=10, font="bold")

        p2 = self.pdf.new_page()
        p2.text("Payment terms", size=14, font="bold")
        p2.gap(4)
        p2.text(f"Payment is due within 30 days of the invoice date, by {due}.", size=11)
        p2.text(f"Please transfer the total amount to IBAN {iban}.", size=11)
        p2.text(f"Quote invoice number {num} as the payment reference.", size=11)
        p2.gap(10)
        p2.text("Late payment", size=14, font="bold")
        p2.gap(4)
        p2.text("Overdue amounts accrue statutory interest at 8 percent per annum.", size=11)
        p2.text("Disputes must be raised in writing within 14 days of receipt.", size=11)
        p2.gap(24)
        p2.text("Page 2 of 2", size=8, x=270)

        t = DocTruth(
            doc_type="Invoice", topic="Financial", start_page=start,
            end_page=self.next_page_no - 1,
            title="INVOICE",
            headings=[seller, "INVOICE", "Bill to", "Line items",
                      "Payment terms", "Late payment"],
            key_values={"Invoice number": num, "Due date": due},
            tables=[rows],
            facts=[
                {"query": f"what is the total amount due on invoice {num}",
                 "answer": f"{total:,.2f}", "page": start},
                {"query": f"which bank account should invoice {num} be paid into",
                 "answer": iban, "page": start + 1},
                {"query": f"what interest is charged on overdue payments for {seller}",
                 "answer": "8 percent per annum", "page": start + 1},
                {"query": f"how much VAT was charged on invoice {num}",
                 "answer": f"{vat:,.2f}", "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_resume(self) -> DocTruth:
        start = self.next_page_no
        name = self._name()
        emp1, emp2 = self._company(), self._company()
        skills = self.rng.sample(
            ["Python", "distributed systems", "PostgreSQL", "Kubernetes", "PyTorch",
             "information retrieval", "Go", "Terraform", "signal processing"], 5)
        degree = self.rng.choice(["MSc Computer Science", "MSc Applied Mathematics",
                                  "BSc Electrical Engineering"])
        uni = self.rng.choice(["Delft University of Technology", "TU Munich",
                               "University of Amsterdam"])
        yr = self.rng.randint(2012, 2018)

        p = self.pdf.new_page()
        p.text(name, size=22, font="bold")
        p.text(f"{name.split()[0].lower()}.{name.split()[1].lower()}@example.com  |  "
               f"+31 6 {self.rng.randint(10000000, 99999999)}", size=9)
        p.gap(6).rule()
        p.text("Curriculum Vitae", size=13, font="bold")
        p.gap(4)
        p.text("Backend and machine-learning engineer with ten years of experience", size=11)
        p.text("building document processing systems at scale.", size=11)
        p.gap(12)
        p.text("Work Experience", size=15, font="bold")
        p.gap(4)
        p.text(f"Senior Engineer, {emp1}, 2019-2025", size=11, font="bold")
        p.text("- Led a team of six engineers on a document ingestion platform.", size=10)
        p.text("- Reduced end-to-end processing latency by 60 percent.", size=10)
        p.text(f"Software Engineer, {emp2}, {yr}-2019", size=11, font="bold")
        p.text("- Built the OCR quality monitoring pipeline.", size=10)
        p.text("- Migrated the search index from Solr to a vector store.", size=10)
        p.gap(12)
        p.text("Education", size=15, font="bold")
        p.gap(4)
        p.text(f"{degree}, {uni}, {yr}", size=11)
        p.gap(12)
        p.text("Skills", size=15, font="bold")
        p.gap(4)
        p.text("- " + ", ".join(skills[:3]), size=10)
        p.text("- " + ", ".join(skills[3:]), size=10)

        t = DocTruth(
            doc_type="Resume", topic="Personal record", start_page=start,
            end_page=self.next_page_no - 1, title=name,
            headings=[name, "Curriculum Vitae", "Work Experience",
                      f"Senior Engineer, {emp1}, 2019-2025",
                      f"Software Engineer, {emp2}, {yr}-2019",
                      "Education", "Skills"],
            key_values={},
            facts=[
                {"query": f"where did {name} study and what degree was obtained",
                 "answer": degree, "page": start},
                {"query": f"how many engineers did {name} lead",
                 "answer": "team of six", "page": start},
                {"query": f"which programming languages and tools does {name} list",
                 "answer": skills[0], "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_passport(self) -> DocTruth:
        start = self.next_page_no
        name = self._name()
        surname, given = name.split()[1].upper(), name.split()[0].upper()
        num = f"N{self.rng.choice('XYZK')}{self.rng.randint(1000000, 9999999)}"
        dob = f"{self.rng.randint(1, 28):02d} {self.rng.choice(['JAN', 'MAR', 'JUL', 'NOV'])} {self.rng.randint(1970, 2000)}"
        expiry = f"{self.rng.randint(1, 28):02d} JUN {self.rng.randint(2026, 2033)}"
        pob = self.rng.choice(CITIES).upper()

        p = self.pdf.new_page()
        p.text("KINGDOM OF THE NETHERLANDS", size=13, font="bold")
        p.text("KONINKRIJK DER NEDERLANDEN", size=10)
        p.gap(6).rule()
        p.text("PASSPORT / PASPOORT", size=18, font="bold")
        p.gap(10)
        xs = [72.0, 260.0]
        for k, v in [("Type / Type", "P"), ("Code / Code", "NLD"),
                     ("Passport No. / Documentnummer", num),
                     ("Surname / Achternaam", surname),
                     ("Given names / Voornamen", given),
                     ("Nationality / Nationaliteit", "Netherlands"),
                     ("Date of birth / Geboortedatum", dob),
                     ("Sex / Geslacht", self.rng.choice(["M", "F"])),
                     ("Place of birth / Geboorteplaats", pob),
                     ("Date of issue / Datum van afgifte", "12 JUN 2021"),
                     ("Date of expiry / Geldig tot", expiry),
                     ("Authority / Autoriteit", "Burgemeester van " + pob.title())]:
            p.columns([k, v], xs, size=10)
        p.gap(16)
        p.text("P<NLD" + surname + "<<" + given + "<" * 12, size=10, font="mono")
        p.text(num + "1NLD" + dob.replace(" ", "") + "<<<<<<<<<<<<<<02", size=10, font="mono")

        t = DocTruth(
            doc_type="Passport", topic="Personal record", start_page=start,
            end_page=self.next_page_no - 1, title="PASSPORT / PASPOORT",
            headings=["KINGDOM OF THE NETHERLANDS", "PASSPORT / PASPOORT"],
            key_values={"Passport No. / Documentnummer": num,
                        "Date of expiry / Geldig tot": expiry,
                        "Date of birth / Geboortedatum": dob},
            facts=[
                {"query": f"what is the passport number of {surname}",
                 "answer": num, "page": start},
                {"query": f"when does the passport of {given} {surname} expire",
                 "answer": expiry, "page": start},
                {"query": f"where was {given} {surname} born",
                 "answer": pob, "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_report(self, n_pages: int = 3) -> DocTruth:
        start = self.next_page_no
        topic = self.rng.choice(["warehouse automation", "cold chain logistics",
                                 "supplier consolidation", "energy retrofit"])
        pct = self.rng.randint(11, 44)
        cost = self.rng.randint(2, 9)
        headings = [f"Feasibility Study: {topic.title()}",
                    "Executive summary", "Introduction", "Method", "Findings",
                    "Cost analysis", "Recommendations", "Appendix A: assumptions"]

        p = self.pdf.new_page()
        p.text(f"Feasibility Study: {topic.title()}", size=20, font="bold")
        p.text(f"Prepared for {self._company()}", size=11)
        p.text("Report reference: FS-" + str(self.rng.randint(100, 999)), size=9)
        p.gap(14)
        p.text("Executive summary", size=15, font="bold")
        p.gap(4)
        p.text(f"This study assesses the feasibility of {topic} across three sites.", size=11)
        p.text(f"Implementation would reduce handling time by {pct} percent within", size=11)
        p.text(f"eighteen months, at an estimated capital cost of {cost} million euro.", size=11)
        p.gap(10)
        p.text("Introduction", size=15, font="bold")
        p.gap(4)
        p.text("Rising throughput has exceeded the capacity of the current layout.", size=11)
        p.text("Three options were evaluated against cost, risk and lead time.", size=11)
        p.gap(10)
        p.text("Method", size=15, font="bold")
        p.gap(4)
        p.text("Site visits were combined with twelve months of throughput telemetry.", size=11)
        p.text("A discrete-event model was calibrated against observed queue lengths.", size=11)
        p.text("Page 1 of " + str(n_pages), size=8, x=270, y=60)

        p2 = self.pdf.new_page()
        p2.text("Findings", size=15, font="bold")
        p2.gap(4)
        p2.text("Queueing at inbound dominates total handling time.", size=11)
        p2.text("Peak-hour congestion accounts for two thirds of the delay.", size=11)
        p2.gap(10)
        p2.text("Cost analysis", size=15, font="bold")
        p2.gap(6)
        rows = [["Option", "Capex EUR m", "Payback years", "Risk"],
                ["A: manual reorganisation", "0.4", "1.2", "low"],
                ["B: partial automation", str(cost), "3.4", "medium"],
                ["C: full automation", str(cost * 3), "7.1", "high"]]
        xs = [72.0, 290.0, 390.0, 480.0]
        p2.columns(rows[0], xs, size=10, font="bold")
        p2.rule()
        for r in rows[1:]:
            p2.columns(r, xs, size=10)
        p2.gap(12)
        p2.text("Option B offers the best balance of payback period and delivery risk.", size=11)
        p2.text("Page 2 of " + str(n_pages), size=8, x=270, y=60)

        p3 = self.pdf.new_page()
        p3.text("Recommendations", size=15, font="bold")
        p3.gap(4)
        p3.text("1. Proceed with option B at the Rotterdam site as a pilot.", size=11)
        p3.text("2. Defer the remaining sites until pilot throughput is verified.", size=11)
        p3.text("3. Renegotiate the inbound carrier contract before installation.", size=11)
        p3.gap(12)
        p3.text("Appendix A: assumptions", size=15, font="bold")
        p3.gap(4)
        p3.text("Labour cost is held flat in real terms across the appraisal period.", size=11)
        p3.text("Equipment life is assumed to be twelve years with no residual value.", size=11)
        p3.text("Page 3 of " + str(n_pages), size=8, x=270, y=60)

        t = DocTruth(
            doc_type="Report", topic="Policy & analysis", start_page=start,
            end_page=self.next_page_no - 1,
            title=f"Feasibility Study: {topic.title()}",
            headings=headings, tables=[rows],
            facts=[
                {"query": f"by how much would {topic} reduce handling time",
                 "answer": f"{pct} percent", "page": start},
                {"query": f"which option is recommended for the {topic} study",
                 "answer": "option B", "page": start + 2},
                {"query": f"what is the payback period of full automation for {topic}",
                 "answer": "7.1", "page": start + 1},
                {"query": f"what assumption was made about equipment life in the {topic} study",
                 "answer": "twelve years", "page": start + 2},
            ],
        )
        self.truth.append(t)
        return t

    def add_email(self) -> DocTruth:
        start = self.next_page_no
        a, b = self._name(), self._name()
        subj = self.rng.choice(["Q3 shipment delay", "onboarding checklist",
                                "budget approval for the pilot", "site visit schedule"])
        dt = f"{self.rng.choice(['Mon', 'Tue', 'Wed'])} {self.rng.randint(1,12)}/{self.rng.randint(1,28)}/2025 {self.rng.randint(8,17)}:{self.rng.randint(10,59)} AM"
        action = self.rng.choice(["send the revised quote by Friday",
                                  "confirm the delivery window with the carrier",
                                  "circulate the minutes before the board meeting"])

        p = self.pdf.new_page()
        p.text(f"From: {a.split()[0].lower()}@example.com", size=10)
        p.text(f"To: {b.split()[0].lower()}@example.com", size=10)
        p.text("Cc: operations@example.com", size=10)
        p.text(f"Sent: {dt}", size=10)
        p.text(f"Subject: RE: {subj}", size=10)
        p.gap(6).rule()
        p.text(f"Hi {b.split()[0]},", size=11)
        p.gap(4)
        p.text(f"Thanks for the update on the {subj}. I have reviewed the figures", size=11)
        p.text("and they look consistent with what we agreed last quarter.", size=11)
        p.gap(6)
        p.text(f"Could you please {action}?", size=11)
        p.gap(6)
        p.text("Kind regards,", size=11)
        p.text(a, size=11)
        p.gap(10).rule()
        p.text(f"From: {b.split()[0].lower()}@example.com", size=9)
        p.text("Sent: earlier the same week", size=9)
        p.text(f"Subject: {subj}", size=9)
        p.text("Original message follows below.", size=9)

        t = DocTruth(
            doc_type="Email", topic=self.rng.choice(["Planning & logistics", "Financial"]),
            start_page=start, end_page=self.next_page_no - 1,
            title=f"RE: {subj}",
            headings=[],      # an email has no heading-styled lines; its header block is key/value
            key_values={"Subject": f"RE: {subj}", "Sent": dt},
            facts=[
                {"query": f"what action was requested in the email about {subj}",
                 "answer": action.split()[0], "page": start},
                {"query": f"who sent the email about {subj}",
                 "answer": a.split()[0].lower(), "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_form(self) -> DocTruth:
        start = self.next_page_no
        ref = f"AC-{self.rng.randint(1000, 9999)}"
        applicant = self._name()
        amount = self._money(1000, 25000)

        p = self.pdf.new_page()
        p.text("APPLICATION FOR EQUIPMENT ALLOWANCE", size=16, font="bold")
        p.text("Form EA-12 (rev. 2024)", size=9)
        p.gap(10).rule()
        p.text("Section 1: Applicant details", size=13, font="bold")
        p.gap(4)
        xs = [72.0, 280.0]
        for k, v in [("Reference number", ref), ("Full name", applicant),
                     ("Department", self.rng.choice(["Operations", "Facilities", "R&D"])),
                     ("Employee number", str(self.rng.randint(100000, 999999))),
                     ("Date of request", "3 February 2025")]:
            p.columns([k + ":", v], xs, size=11)
        p.gap(10)
        p.text("Section 2: Amount requested", size=13, font="bold")
        p.gap(4)
        for k, v in [("Amount requested EUR", f"{amount:,.2f}"),
                     ("Cost centre", f"CC-{self.rng.randint(100,999)}"),
                     ("Approval required", "Yes" if amount > 5000 else "No")]:
            p.columns([k + ":", v], xs, size=11)
        p.gap(10)
        p.text("Section 3: Declaration", size=13, font="bold")
        p.gap(4)
        p.text("I confirm the information given above is complete and correct.", size=11)
        p.text("Signature: ______________________   Date: ______________", size=11)

        t = DocTruth(
            doc_type="Form", topic="Planning & logistics", start_page=start,
            end_page=self.next_page_no - 1,
            title="APPLICATION FOR EQUIPMENT ALLOWANCE",
            headings=["APPLICATION FOR EQUIPMENT ALLOWANCE",
                      "Section 1: Applicant details", "Section 2: Amount requested",
                      "Section 3: Declaration"],
            key_values={"Reference number": ref, "Full name": applicant,
                        "Amount requested EUR": f"{amount:,.2f}"},
            facts=[
                {"query": f"how much was requested on allowance form {ref}",
                 "answer": f"{amount:,.2f}", "page": start},
                {"query": f"who submitted equipment allowance form {ref}",
                 "answer": applicant, "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_letter(self) -> DocTruth:
        start = self.next_page_no
        sender, recipient = self._company(), self._name()
        ref = f"REF/{self.rng.randint(2024, 2025)}/{self.rng.randint(100, 999)}"
        weeks = self.rng.randint(2, 9)

        p = self.pdf.new_page()
        p.text(sender, size=17, font="bold")
        p.text(f"{self.rng.randint(1,90)} Havenstraat, {self.rng.choice(CITIES)}", size=9)
        p.gap(20)
        p.text(recipient, size=11)
        p.text(f"{self.rng.randint(1,200)} Kerkstraat", size=11)
        p.text(self.rng.choice(CITIES), size=11)
        p.gap(14)
        p.text(f"Our reference: {ref}", size=10)
        p.text("Date: 21 January 2025", size=10)
        p.gap(12)
        p.text(f"Dear {recipient.split()[1]},", size=11)
        p.gap(6)
        p.text("Thank you for your enquiry regarding the supply agreement.", size=11)
        p.text(f"We can confirm that delivery will commence within {weeks} weeks", size=11)
        p.text("of a signed order, subject to the terms enclosed.", size=11)
        p.gap(6)
        p.text("Please do not hesitate to contact us should you require", size=11)
        p.text("any further information.", size=11)
        p.gap(10)
        p.text("Yours sincerely,", size=11)
        p.gap(18)
        p.text("A. Bakker", size=11)
        p.text("Commercial Director", size=10)

        t = DocTruth(
            doc_type="Letter", topic="Planning & logistics", start_page=start,
            end_page=self.next_page_no - 1, title=sender, headings=[sender],
            key_values={"Our reference": ref},
            facts=[
                {"query": f"how soon will delivery start under reference {ref}",
                 "answer": f"{weeks} weeks", "page": start},
            ],
        )
        self.truth.append(t)
        return t

    def add_memo(self) -> DocTruth:
        start = self.next_page_no
        subj = self.rng.choice(["revised travel policy", "server room access",
                                "quarterly stock count"])
        date = "9 February 2025"

        p = self.pdf.new_page()
        p.text("INTERNAL MEMORANDUM", size=16, font="bold")
        p.gap(8).rule()
        xs = [72.0, 160.0]
        p.columns(["To:", "All department heads"], xs, size=11)
        p.columns(["From:", self._name() + ", Head of Operations"], xs, size=11)
        p.columns(["Date:", date], xs, size=11)
        p.columns(["Subject:", subj.title()], xs, size=11)
        p.gap(12)
        p.text("Purpose", size=13, font="bold")
        p.gap(4)
        p.text(f"This memo sets out the changes to the {subj}, effective 1 March.", size=11)
        p.gap(8)
        p.text("Action required", size=13, font="bold")
        p.gap(4)
        p.text("Department heads should brief their teams before the end of the month.", size=11)
        p.text("Questions may be directed to the operations mailbox.", size=11)

        t = DocTruth(
            doc_type="Memo", topic="Policy & analysis", start_page=start,
            end_page=self.next_page_no - 1, title="INTERNAL MEMORANDUM",
            headings=["INTERNAL MEMORANDUM", "Purpose", "Action required"],
            key_values={"Subject": subj.title(), "Date": date},
            facts=[
                {"query": f"when do the {subj} changes take effect",
                 "answer": "1 March", "page": start},
            ],
        )
        self.truth.append(t)
        return t

    # -- assembly -----------------------------------------------------------------
    GENERATORS = ("invoice", "resume", "passport", "report", "email", "form",
                  "letter", "memo")

    def build(self, plan: list[str]) -> "PacketFactory":
        for kind in plan:
            getattr(self, f"add_{kind}")()
        return self

    def save(self, pdf_path: str | Path) -> dict:
        pdf_path = Path(pdf_path)
        self.pdf.save(pdf_path)
        return {
            "packet_id": pdf_path.stem,
            "source_path": str(pdf_path),
            "n_pages": len(self.pdf.pages),
            "documents": [t.to_dict() for t in self.truth],
        }


# The packet plans are split into a DEVELOPMENT and an EVALUATION set, and every threshold,
# weight and knob in the system is fitted on the development set only. Reporting numbers on the
# same packets used to choose the geometry-prior weight, the retrieval fusion weight and the
# no-answer threshold would make those numbers the best of many attempts rather than a
# measurement.
#
# The composition of each set is deliberate rather than random:
#
# * The brief's own example shape (invoice / resume / passport) appears in both.
# * Adjacent single-page documents are the hardest boundary case, so several plans place them
#   back to back.
# * A plan with a single multi-page document is a packet with *no* internal boundary, which
#   catches a splitter that has learned to always split somewhere.
# * A plan of eight single-page documents catches the opposite failure, a splitter biased
#   toward long documents.
# * The evaluation set contains type *sequences* absent from development (three consecutive
#   invoices, a report between two passports), so it tests generalisation rather than recall of
#   a layout it has already seen.

DEV_PLANS = [
    ["invoice", "resume", "passport"],
    ["email", "email", "report", "invoice"],
    ["passport", "passport", "letter", "memo", "resume"],
    ["report", "form", "email", "invoice", "letter"],
    ["report"],
    ["email", "memo", "letter", "passport", "form", "email", "invoice", "resume"],
]

EVAL_PLANS = [
    ["invoice", "resume", "passport"],
    ["invoice", "invoice", "invoice", "email"],
    ["form", "resume", "report", "passport", "memo"],
    ["passport", "report", "passport"],
    ["memo", "letter", "email", "email", "form"],
    ["report", "invoice"],
    ["resume", "resume", "letter"],
    ["email", "form", "passport", "invoice", "memo", "report", "letter", "resume"],
]

PLAN_SETS = {"dev": DEV_PLANS, "eval": EVAL_PLANS}


def default_plans(split: str = "eval") -> list[list[str]]:
    if split not in PLAN_SETS:
        raise ValueError(f"unknown split {split!r}; expected {sorted(PLAN_SETS)}")
    return PLAN_SETS[split]


def generate_corpus(out_dir: str | Path, seed: int = 0, split: str = "eval",
                    plans: list[list[str]] | None = None) -> dict:
    """Write one split's packets and a ground-truth JSON covering all of them.

    The seed is offset by the split so the two sets never share generated content -- the same
    plan on the same seed would otherwise produce a byte-identical packet in both, and tuning
    on development would then be tuning on evaluation.
    """
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = plans if plans is not None else default_plans(split)
    offset = 0 if split == "dev" else 5000

    packets = []
    for i, plan in enumerate(plans, start=1):
        f = PacketFactory(seed=offset + seed * 100 + i)
        f.build(plan)
        packets.append(f.save(out_dir / f"packet_{i:02d}.pdf"))

    truth = {"seed": seed, "split": split, "n_packets": len(packets), "packets": packets}
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2),
                                               encoding="utf-8")
    return truth


def generate_all(root: str | Path = "data/synthetic", seed: int = 0) -> dict:
    """Write both splits under `root/dev` and `root/eval`."""
    root = Path(root)
    return {split: generate_corpus(root / split, seed=seed, split=split)
            for split in PLAN_SETS}
