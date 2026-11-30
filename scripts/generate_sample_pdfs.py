"""Generate clearly labelled synthetic demonstration PDFs for EduPilot AI.

All institutions, policies, timelines, and support contacts in these files are
100% fictional and created solely for portfolio and demonstration purposes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


def _build_styles():
    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=base["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCopy",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=8,
    )
    return title_style, subtitle_style, h1_style, body_style


def _make_pdf(output_path: Path, title: str, pages: List[List[Dict[str, str]]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title_style, subtitle_style, h1_style, body_style = _build_styles()

    def _header_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(
            20 * mm,
            12 * mm,
            "SYNTHETIC DEMONSTRATION DOCUMENT — Northbridge Metropolitan University (Fictional)",
        )
        canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=22 * mm,
        title=title,
        invariant=1,
    )

    story = []
    for page_idx, sections in enumerate(pages):
        if page_idx == 0:
            story.append(Paragraph(title, title_style))
            story.append(
                Paragraph(
                    "Fictional Demonstration Policy Document | Northbridge Metropolitan University | "
                    "For EduPilot AI Portfolio & RAG Demonstration Only",
                    subtitle_style,
                )
            )
        for sec in sections:
            story.append(Paragraph(sec["heading"], h1_style))
            for para in sec["paragraphs"]:
                story.append(Paragraph(para, body_style))
            story.append(Spacer(1, 4))
        if page_idx < len(pages) - 1:
            story.append(PageBreak())

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)


def generate_all_sample_pdfs(output_dir: Path) -> List[Path]:
    """Generate the three synthetic sample PDFs and return their file paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. sample_academic_policy.pdf (4 pages)
    # ------------------------------------------------------------------
    policy_pages = [
        [
            {
                "heading": "1. Purpose and Scope of Academic Integrity",
                "paragraphs": [
                    "Northbridge Metropolitan University (fictional demonstration institution) "
                    "upholds academic integrity as the cornerstone of scholarly inquiry, fair "
                    "assessment, and trustworthy credentials. This policy applies to all "
                    "undergraduate and postgraduate coursework students across every faculty.",
                    "Plagiarism is defined as presenting another person's or system's ideas, "
                    "words, code, datasets, or creative outputs as one's own without proper "
                    "acknowledgement. Self-plagiarism (reusing previously graded work without "
                    "written unit coordinator approval) is also treated as a breach.",
                    "Generative AI Disclosure Rule: Unless an assessment brief explicitly "
                    "prohibits generative AI, students may use AI tools for brainstorming, "
                    "language polishing, or concept clarification, provided they include a "
                    "short AI Usage Statement naming the tool and describing how it was used. "
                    "Submitting unverified AI-generated text or fabricated citations constitutes "
                    "academic misconduct.",
                ],
            }
        ],
        [
            {
                "heading": "2. Assessment Submission and Late Penalties",
                "paragraphs": [
                    "All written assignments must be submitted electronically via the Northbridge "
                    "Learning Portal prior to 23:59 local campus time on the published due date. "
                    "Students are responsible for retaining submission confirmation receipts.",
                    "Late Submission Penalty Schedule: Work submitted after the deadline without an "
                    "approved extension incurs a deduction of 5% of the maximum available mark per "
                    "calendar day (including weekends and public holidays), calculated up to 5 "
                    "calendar days. Submissions received more than 5 calendar days (120 hours) "
                    "after the due date receive a mark of zero unless Special Consideration is granted.",
                    "Short Extension Requests: Students experiencing short-term unexpected "
                    "disruption may apply for a single 72-hour (3 calendar day) short extension "
                    "per assessment via the Student Portal. Short extension applications must be "
                    "lodged BEFORE the original submission deadline; retrospective short extensions "
                    "are not permitted under this rule.",
                ],
            }
        ],
        [
            {
                "heading": "3. Special Consideration and Deferred Examinations",
                "paragraphs": [
                    "Students affected by serious illness, bereavement, or unavoidable emergency "
                    "circumstances exceeding 3 days may apply for Special Consideration. Applications "
                    "must be submitted within 3 working days of the assessment due date or scheduled "
                    "examination, accompanied by independent supporting evidence such as a medical "
                    "certificate or statutory declaration.",
                    "Where Special Consideration is approved for a final examination, the student "
                    "is scheduled for a Deferred Examination during the official Supplementary and "
                    "Deferred Assessment Period held in Weeks 14 to 15 of the academic term.",
                    "In practical laboratory units, students must attend at least 80% of scheduled "
                    "laboratory sessions to satisfy hurdle participation requirements unless an "
                    "approved Accessibility Learning Plan specifies alternative arrangements.",
                ],
            }
        ],
        [
            {
                "heading": "4. Grade Reviews, Academic Appeals, and Academic Standing",
                "paragraphs": [
                    "Informal Grade Review: Students who believe an assessment mark contains an "
                    "administrative error or misapplied rubric criterion must first request an "
                    "informal review from the Unit Coordinator within 5 working days of mark release.",
                    "Formal Academic Appeal: If the informal review does not resolve the concern, "
                    "students may lodge a Formal Academic Appeal with the Faculty Academic Appeals "
                    "Committee within 10 working days of receiving the formal review outcome. Appeals "
                    "require documented procedural grounds rather than simple disagreement with academic judgement.",
                    "Academic Standing: Students maintaining a Weighted Average Mark (WAM) of 50% or "
                    "above and passing at least 50% of enrolled credit points per semester remain in "
                    "Good Academic Standing. Falling below 50% credit completion triggers Academic Caution.",
                ],
            }
        ],
    ]

    # ------------------------------------------------------------------
    # 2. sample_assessment_guidelines.pdf (3 pages)
    # ------------------------------------------------------------------
    assessment_pages = [
        [
            {
                "heading": "1. Criterion-Referenced Grading Standards & Word Count Rules",
                "paragraphs": [
                    "Northbridge Metropolitan University uses criterion-referenced assessment rather "
                    "than norm-referenced grading curves. Every summative task is accompanied by a "
                    "published marking rubric specifying evaluation dimensions and performance bands.",
                    "Official Grade Descriptors: High Distinction (HD: 80–100%) demonstrates original "
                    "critical synthesis and rigorous evidence; Distinction (D: 70–79%) shows strong "
                    "analytical depth; Credit (C: 60–69%) reflects sound understanding with minor gaps; "
                    "Pass (P: 50–59%) satisfies core learning outcomes; Fail (N: 0–49%) indicates "
                    "core requirements were not met.",
                    "Word Count Tolerance Rule: Written assignments must remain within plus or minus "
                    "10% (+/- 10%) of the stated target word count. The title page, table of contents, "
                    "reference list, and approved appendices are excluded from the word count. Excess "
                    "text beyond +10% may not be read by markers.",
                ],
            }
        ],
        [
            {
                "heading": "2. Structuring Analytical Essays and Referencing Standards",
                "paragraphs": [
                    "Analytical essays and business case reports should follow a clear academic "
                    "structure: (1) an introduction establishing thesis scope and context, (2) "
                    "thematically organised body sections with explicit topic sentences and peer-reviewed "
                    "evidence, (3) critical evaluation of counter-arguments or limitations, and (4) a "
                    "synthesising conclusion without introducing new empirical claims.",
                    "Default Referencing Style: Unless a unit outline specifies IEEE (common in "
                    "Engineering and Computing) or AGLC4 (Law), students must use APA 7th Edition "
                    "for both in-text citations and the alphabetical reference list.",
                    "Evidence Quality Standard: At least 70% of cited literature in second- and "
                    "third-year research tasks should come from peer-reviewed journal articles, "
                    "academic books, or authoritative primary government/institutional datasets.",
                ],
            }
        ],
        [
            {
                "heading": "3. Group Work, Presentations, and Formative Similarity Checks",
                "paragraphs": [
                    "Group Assessment Contribution: All group projects must include a signed Team "
                    "Contribution Log documenting each member's deliverables. Where verified "
                    "contribution discrepancies exceed 25%, Unit Coordinators may apply individual "
                    "mark moderation supported by peer evaluation records.",
                    "Formative Similarity Checking: Students are encouraged to submit early drafts "
                    "to the Practice Turnitin Inbox up to 48 hours prior to the deadline to inspect "
                    "text-matching reports and correct accidental citation omissions.",
                    "Oral Presentations: Slide decks should use concise visual signposting rather than "
                    "dense prose paragraphs. Typical undergraduate presentations allow 8 minutes "
                    "of delivery followed by 2 minutes of Q&A.",
                ],
            }
        ],
    ]

    # ------------------------------------------------------------------
    # 3. sample_student_support_faq.pdf (3 pages)
    # ------------------------------------------------------------------
    support_pages = [
        [
            {
                "heading": "1. Academic Skills Centre & Peer Assisted Study Sessions (PASS)",
                "paragraphs": [
                    "Where can I get help with academic writing, essay structure, or referencing? "
                    "The Academic Skills Centre offers free 30-minute one-on-one consultations "
                    "(on-campus and online via video) Monday to Friday from 10:00 to 16:00. "
                    "Appointments can be booked up to 7 days ahead through the Student Hub.",
                    "What are Peer Assisted Study Sessions (PASS)? PASS provides weekly, voluntary "
                    "50-minute group study workshops facilitated by senior students who previously "
                    "achieved Distinction or High Distinction in foundational quantitative and "
                    "programming units. No registration fee applies.",
                    "Can tutors proofread and edit my entire assignment? No. Academic Skills advisors "
                    "provide formative feedback on up to 500 words of a draft to teach self-editing "
                    "strategies; they do not proofread or rewrite complete submissions.",
                ],
            }
        ],
        [
            {
                "heading": "2. Student Wellbeing, Counselling & Accessibility Plans",
                "paragraphs": [
                    "How do I access confidential counselling support? Northbridge Wellbeing Services "
                    "provides up to 6 free confidential counselling sessions per semester for enrolled "
                    "students. Walk-in triage operates weekdays 09:00–17:00 in Building C, Level 2, "
                    "and an after-hours 24/7 Student Crisis Support Line operates on 1800-555-0199 (fictional).",
                    "How do students with disabilities or chronic health conditions arrange exam "
                    "adjustments? Students can meet an Accessibility Advisor to establish a formal "
                    "Learning Access Plan (LAP). Typical adjustments include extra examination time "
                    "(usually 10 to 15 minutes per hour), rest breaks, or alternative assessment formats. "
                    "LAP requests should be lodged at least 3 weeks before examination periods.",
                ],
            }
        ],
        [
            {
                "heading": "3. Library Support, IT Helpdesk & Emergency Financial Grants",
                "paragraphs": [
                    "What library and digital study resources are available? The Northbridge Library "
                    "Research Desk offers 24/7 online chat support for database searching and citation "
                    "managers (Zotero and EndNote). Students experiencing hardware failure may borrow "
                    "a campus loan laptop for up to 7 calendar days per loan period free of charge.",
                    "What financial support exists for unexpected hardship? Enrolled students facing "
                    "sudden financial distress (such as urgent housing, medical, or textbook costs) "
                    "may apply for an Emergency Student Micro-Grant of up to $750 AUD per semester "
                    "through Student Financial Advocacy. Processing takes approximately 5 working days.",
                    "How do I contact IT Support? The Campus IT Service Desk handles portal access, "
                    "multi-factor authentication resets, and Wi-Fi setup via helpdesk@northbridge.example.edu "
                    "or Building A, Ground Floor (08:30–18:00 weekdays).",
                ],
            }
        ],
    ]

    p1 = output_dir / "sample_academic_policy.pdf"
    p2 = output_dir / "sample_assessment_guidelines.pdf"
    p3 = output_dir / "sample_student_support_faq.pdf"

    _make_pdf(p1, "Academic Integrity, Submission & Appeals Policy", policy_pages)
    _make_pdf(p2, "Coursework Assessment & Rubric Guidelines", assessment_pages)
    _make_pdf(p3, "Student Support, Wellbeing & Campus Services FAQ", support_pages)

    return [p1, p2, p3]


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "data" / "sample_data"
    created = generate_all_sample_pdfs(default_out)
    for item in created:
        print(f"Generated: {item}")
