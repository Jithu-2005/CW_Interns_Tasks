# GenAI Engineering Task — HR Policy & Leave Assistant

**Timeline:** 1–2 Days
**Scope:** focus on Backend & AI Agent . (any ui is ok ).
**Constraints:** Use only free-tier or local models/tools. Free AI coding assistants may be used, but you must independently understand, explain, debug, and modify your solution during a live review.
**Design Ownership:** All technical and architectural decisions (frameworks, retrieval approach, storage, API design, testing) are yours and must be justified.

---

## 1. Problem Statement

Build a conversational HR Policy & Leave Assistant that helps employees:
1. Understand company HR policies accurately from a prepared knowledge base.
2. Check their leave balances.
3. Submit leave requests safely with deterministic validation.
4. Check the status of an existing leave request.

The assistant must handle both **single-intent** and **multi-intent** user messages cleanly across multi-turn conversations.

---

## 2. Domain Data & Business Rules

### Supplied Data (`task_data/`)
You are provided with a multi-document HR policy knowledge base (`task_data/policies/`) and mock employee leave balances (`task_data/employees.json`):
- **Leave Policy (`leave_policy.md`):** Annual, sick, casual, parental, and special leave rules, carry-forward limits, probation rules, notice periods, and medical documentation requirements.
- **Work-From-Home & Mobility Policy (`wfh_policy.md`):** Hybrid schedule, extended domestic WFH, working from abroad rules, stipends, and security requirements.
- **Holiday Calendar (`holiday_calendar.md`):** 2026 mandatory holidays, December schedule, optional/floating holiday catalog, and on-call comp-off rules.
- **Travel & Expense Policy (`travel_and_expense_policy.md`):** Domestic/international travel limits, per diem, receipts, and approval tiers.
- **Benefits & Workplace Policy (`benefits_and_workplace_policy.md`):** Health insurance, L&D allowance, referral bonuses, IT assets, and workplace guidelines.

### Business Rules
1. Requested leave `days` must be a positive whole number and cannot exceed the employee's available balance for that leave type.
2. Leave `start_date` must be valid and cannot be in the past.
3. Sick leave requests for **more than 2 consecutive days** must be saved with status `PENDING_MEDICAL_DOC_REVIEW`; all other valid requests are saved as `SUBMITTED`.
4. Duplicate leave requests for the same employee, leave type, and start date must be prevented and clearly rejected.

---

## 3. Functional Requirements

### Knowledge Base Q&A (RAG)
- Answer policy questions strictly from the knowledge base and cite the relevant source document in every policy answer.
- If requested information is not present in the knowledge base, clearly state that it is unavailable—never fabricate an answer.

### Multi-Intent Handling
- Detect and handle multiple intents within a single user message (e.g., policy question + leave balance check, multiple policy questions + unsupported request, or balance check + leave application).
- Execute read-only and policy intents immediately even if a write intent in the same message still needs missing information or user confirmation.
- Gracefully handle unsupported or out-of-scope requests without disrupting valid intents in the same turn.

### Leave Operations & Multi-Turn Conversations
- Retrieve an employee's current leave balances across leave types.
- Collect missing details (`employee_id`, `leave_type`, `start_date`, `days`) across multiple turns without asking the user to repeat already provided information.
- Enforce all business rules deterministically before allowing a leave request to be submitted.
- Require **explicit user confirmation** before creating any leave record.
- If the user modifies any detail after seeing a confirmation summary, invalidate the prior confirmation, revalidate all rules, and request fresh confirmation.
- If the user cancels before confirming, create no record.
- Retrieve the status of an existing leave request.

---

## 4. Non-Functional Requirements

- **Persistence:** Submitted leave records must persist after an application restart. *(Persisting conversation history across restarts is a plus, not mandatory.)*
- **Session Isolation:** Separate conversation sessions must remain isolated so one conversation's state does not leak into another.
- **Error Handling & Reliability:** Handle invalid inputs, missing data, and external model failures gracefully without crashing or exposing raw internal tracebacks.
- **Logging:** Include clear operational logs to help trace routing decisions, tool calls, and errors. *(Tracing tools like Langfuse are optional.)*
- **Reproducibility & Maintainability:** Provide clean dependency management, an environment template (`.env.example` with no real secrets), and clear setup/run instructions so the project runs cleanly in a fresh environment.
- **Testing:** Include automated tests covering core functional behavior, business rules, RAG grounding/refusal, multi-intent handling, and confirmation flow.

---

## 5. Acceptance Scenarios

| # | User Input / Scenario | Expected Behaviour |
|---:|---|---|
| 1 | *"What is the sick leave carry-forward rule, and how many sick leaves do I have left?"* | Answers from the leave policy with source citation **and** returns the employee's sick leave balance. |
| 2 | *"Can I work from abroad, what are the December holidays, and what is the CEO's salary?"* | Answers both policy questions with citations and explicitly states that the CEO's salary is unavailable. |
| 3 | *"Check my leave balance and apply for 3 days of sick leave starting next Monday."* | Returns balance immediately, validates rules, flags `PENDING_MEDICAL_DOC_REVIEW`, and requests explicit confirmation before creating a record. |
| 4 | *"Actually, make it 2 days instead."* → *"Confirm"* | Invalidates prior confirmation, revalidates (now `SUBMITTED`), and creates the leave record only after confirmation. |
| 5 | *"Apply for 50 days of casual leave."* | Deterministically rejects the request (exceeds available balance) without entering confirmation. |
| 6 | Restart the application and check the status of the submitted leave request | The saved leave request is still retrievable with the correct status. |

---

## 6. Deliverables & Review

1. **GitHub Repository** containing:
   - Source code and prepared policy documents
   - Automated test suite
   - `README.md` with setup/run instructions and a brief summary of your key design choices
   - Configuration template (`.env.example`) with placeholder values only
