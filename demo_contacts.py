from __future__ import annotations

from contact_rag import Contact, ContactIntelligenceSystem


def seed_and_test() -> None:
    crm = ContactIntelligenceSystem()

    crm.upsert_contact(
        Contact(
            contact_id="sample_mentor",
            name="Alex Example",
            role="Faculty Mentor",
            org="Example University",
            tags=["mentor", "ai-ml", "hackathon", "prototypes"],
            notes=[
                "Guided a fictional technical prototype.",
                "Reviewed a sample RAG pipeline architecture.",
            ],
        )
    )

    crm.upsert_contact(
        Contact(
            contact_id="sample_reviewer",
            name="Casey Sample",
            role="Faculty Mentor",
            org="Example University",
            tags=["mentor", "projects", "review"],
            notes=["Reviewed sample full-stack project milestones."],
        )
    )

    crm.upsert_contact(
        Contact(
            contact_id="sample_peer",
            name="Jordan Demo",
            role="Student Peer",
            org="Example University",
            handle="@jordan_demo",
            tags=["college", "btech-cse", "peer"],
            notes=["Discussed sample coursework and project routines."],
        )
    )

    print("1. Semantic query:")
    print(crm.ask("Who mentored the hackathon prototype and knows about RAG?"))

    print("\n2. Exact handle query:")
    print(crm.ask("Who has the handle @jordan_demo?"))

    print("\n3. Out-of-scope query:")
    print(crm.ask("Find a contact who is not in the sample records."))


if __name__ == "__main__":
    seed_and_test()
