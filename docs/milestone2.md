<div dir="rtl">

# אבן דרך 2: הסוכן לניקוי וטעינת קובצי מכירות כגרף LangGraph

**מגיש:** יוסף עישאן (Yousef Ishan), הגשה אישית באישור המרצה · **מאגר:** https://github.com/19yousef/ai-agents-milestone1

כל המספרים כאן מהרצה אמיתית של `python -m src.graph_demo --demo all` או של הבדיקות, עם **מודל MOCK** (`MockModel`, בלי LLM), **מסד MOCK** (`MockPostgres`, בזיכרון) וכשלים מוזרקים (MOCK).

**שחזור:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/19yousef/ai-agents-milestone1/blob/main/notebook.ipynb) או הפקודות ב-[README](../README.md): `pip install -r requirements.txt`, `pytest`, `python -m src.graph_demo --demo all`.

## 1. הגרף

העיקרון לא השתנה מאבן דרך 1: המודל **מבקש**, הקוד **מחליט**.

### תרשים סקירה

זהו פישוט: המעבר "via decide" מקצר את החזרה ל-decide אחרי כל כלי, והתיבה any tool מאחדת את הצמתים שמובילים לצומתי העצירה. התרשים המלא הוא `docs/graph_all_events.mmd`, ומופיע בהמשך.

```mermaid
graph TD
    precheck -->|"FILE_OK"| profile_file
    profile_file --> decide
    decide -->|"TOOL_REQUESTED"| check_request
    check_request -->|"RUN_TRANSFORM"| apply_transform
    apply_transform -->|"via decide"| validate_data
    validate_data -->|"via decide, no approval needed"| load_to_db
    validate_data -->|"via decide, over 10% rejected"| await_approval
    await_approval -->|"APPROVED"| load_to_db
    await_approval -->|"REJECTED"| report
    load_to_db -->|"STEP_RETRY (every tool has this loop)"| load_to_db
    load_to_db -->|"via decide, FINAL"| report
    decide -->|"CLARIFY"| ask_user
    ask_user -->|"USER_REPLIED"| decide
    ask_user[["ask_user: interrupt()"]]
    await_approval[["await_approval: interrupt()"]]
    any_step(["any tool, decide, check_request or precheck"])
    any_step -->|"REPEATED_FAILURE"| stopped_repeat
    any_step -->|"BUDGET_EXHAUSTED"| stopped_budget
    any_step -->|"MODEL_FAILED / FILE_REJECTED"| failed
    any_step -->|"CLARIFY_LIMIT"| stopped_clarify
```

### המצב (State) וה-reducers

`State` ב-`src/graph_state.py` הוא `TypedDict` של נתונים פשוטים בלבד (מילונים, רשימות, מחרוזות ומספרים). המסד, הקבצים והמודל אינם במצב; הצמתים מקבלים אותם ב-closure (`Deps`).

| שדות | עדכון | למה |
|---|---|---|
| `user_texts`, `messages`, `approved_batches`, `tool_log`, `trace` | `operator.add` | הצטברות: צומת מחזיר רק את הפריט החדש |
| `validations` | `operator.or_` | מיזוג מילון: קובץ ← תוצאת הוולידציה האחרונה שלו |
| `user_id`, `thread_id`, `step`, `max_steps`, `attempts`, `request`, `event`, `notes`, `question`, `stop_reason`, `answer` ועוד | החלפה | רק הערך האחרון חשוב |

### 14 הצמתים לפי תפקיד

| תפקיד | צמתים |
|---|---|
| בדיקות מקדימות בקוד | `precheck` |
| המודל מבקש | `decide` |
| הקוד מאמת ומחליט | `check_request` |
| ארבעת הכלים שבהצעה | `profile_file`, `apply_transform`, `validate_data`, `load_to_db` |
| עצירה לאדם (`interrupt`) | `ask_user`, `await_approval` |
| סיום | `report`, `failed`, `stopped_repeat`, `stopped_budget`, `stopped_clarify` |

### הקשתות המותנות

כל צומת מחזיר `event`, והפונקציה `by_event` בוחרת לפיו את הצומת הבא ממפה. כל המעברים נמצאים גם כנתונים בטבלה `TRANSITIONS` (41 שורות), כאן מקובצים לפי צומת המקור:

| מקור (מספר שורות) | אירוע ← צומת הבא |
|---|---|
| `precheck` (4) | FILE_OK ← `profile_file`; FILE_MISSING ← `ask_user`; FILE_REJECTED ← `failed`; CLARIFY_LIMIT ← `stopped_clarify` |
| `decide` (5) | TOOL_REQUESTED ← `check_request`; FINAL ← `report`; CLARIFY ← `ask_user`; CLARIFY_LIMIT ← `stopped_clarify`; MODEL_FAILED ← `failed` |
| `check_request` (8) | RUN_PROFILE, RUN_TRANSFORM, RUN_VALIDATE, RUN_LOAD ← צומת הכלי המתאים; NEEDS_APPROVAL ← `await_approval`; REQUEST_REJECTED ← `decide`; REPEATED_FAILURE ← `stopped_repeat`; BUDGET_EXHAUSTED ← `stopped_budget` |
| `ask_user` (2) | USER_REPLIED ← `decide`; FILE_REPLIED ← `precheck` |
| `await_approval` (2) | APPROVED ← `load_to_db`; REJECTED ← `report` |
| כל אחד מ-4 הכלים (5 × 4) | STEP_OK, STEP_FAILED ← `decide`; STEP_RETRY ← אותו כלי; REPEATED_FAILURE ← `stopped_repeat`; BUDGET_EXHAUSTED ← `stopped_budget` |

`test_path_maps_equal_the_transitions_table` משווה את הטבלה למפות, ו-`test_compiled_graph_has_exactly_the_edges_of_the_table` משווה אותה לגרף המקומפל.

### לולאת מודל–כלים ותקציב הצעדים

- **הלולאה:** `decide` (המודל מבקש) ← `check_request` (הקוד מאמת) ← צומת הכלי (מריץ) ← חזרה ל-`decide` עם התוצאה. היא נגמרת ב-final, בשאלה למשתמש, בכשל או בצומת עצירה.
- **התקציב:** 10 צעדים להרצה; כל ניסיון של כלי וכל בקשה שנדחתה עולים צעד. הבדיקה היא הפעולה הראשונה ב-`check_request` וגם בתחילת כל צומת כלי, ולכן עצירת תקציב קורית לפני שכלי רץ.
- **רשת ביטחון:** `recursion_limit` הוא `3*max_steps+10`, כלומר 40. ההרצה הארוכה ביותר בבדיקות עברה 32 צמתים, כך שהתקציב שלנו עוצר קודם.

### התרשים המלא

נוצר מהטבלה `TRANSITIONS` ולא ביד. שני אירועים שמובילים לאותו צומת חולקים חץ.

```mermaid
graph TD
    __start__([START])
    __end__([END])
    __start__ --> precheck
    precheck -->|"FILE_OK"| profile_file
    precheck -->|"FILE_MISSING"| ask_user
    precheck -->|"FILE_REJECTED"| failed
    precheck -->|"CLARIFY_LIMIT"| stopped_clarify
    decide -->|"TOOL_REQUESTED"| check_request
    decide -->|"FINAL"| report
    decide -->|"CLARIFY"| ask_user
    decide -->|"CLARIFY_LIMIT"| stopped_clarify
    decide -->|"MODEL_FAILED"| failed
    check_request -->|"RUN_PROFILE"| profile_file
    check_request -->|"RUN_TRANSFORM"| apply_transform
    check_request -->|"RUN_VALIDATE"| validate_data
    check_request -->|"RUN_LOAD"| load_to_db
    check_request -->|"NEEDS_APPROVAL"| await_approval
    check_request -->|"REQUEST_REJECTED"| decide
    check_request -->|"REPEATED_FAILURE"| stopped_repeat
    check_request -->|"BUDGET_EXHAUSTED"| stopped_budget
    ask_user -->|"FILE_REPLIED"| precheck
    ask_user -->|"USER_REPLIED"| decide
    await_approval -->|"APPROVED"| load_to_db
    await_approval -->|"REJECTED"| report
    profile_file -->|"STEP_OK / STEP_FAILED"| decide
    profile_file -->|"STEP_RETRY"| profile_file
    profile_file -->|"REPEATED_FAILURE"| stopped_repeat
    profile_file -->|"BUDGET_EXHAUSTED"| stopped_budget
    apply_transform -->|"STEP_OK / STEP_FAILED"| decide
    apply_transform -->|"STEP_RETRY"| apply_transform
    apply_transform -->|"REPEATED_FAILURE"| stopped_repeat
    apply_transform -->|"BUDGET_EXHAUSTED"| stopped_budget
    validate_data -->|"STEP_OK / STEP_FAILED"| decide
    validate_data -->|"STEP_RETRY"| validate_data
    validate_data -->|"REPEATED_FAILURE"| stopped_repeat
    validate_data -->|"BUDGET_EXHAUSTED"| stopped_budget
    load_to_db -->|"STEP_OK / STEP_FAILED"| decide
    load_to_db -->|"STEP_RETRY"| load_to_db
    load_to_db -->|"REPEATED_FAILURE"| stopped_repeat
    load_to_db -->|"BUDGET_EXHAUSTED"| stopped_budget
    report --> __end__
    failed --> __end__
    stopped_repeat --> __end__
    stopped_budget --> __end__
    stopped_clarify --> __end__
```

## 2. המסלולים: תוצאות, עקבות ובדיקות

קובצי העקבות נמצאים ב-`docs/traces/graph/`. כל שורה בהם היא `NODE:EVENT` ושינוי המצב של צומת אחד (`stream_mode="updates"`). הבדיקות ב-`tests/test_graph.py`.

| מסלול | תוצאה | קובץ עקבות | בדיקה |
|---|---|---|---|
| (א) נתונים קיימים: הצלחה | `final`, 8/10, 46 שורות | `success.jsonl` | `test_route_a_success` |
| (ב) חסר פורמט תאריך: עצירה וחידוש | `final`, 8/10, 46 שורות | `missing_info.jsonl` | `test_route_b_missing_date_format_pauses_and_resumes` |
| (ג1) כשל מסד אחד, ואז הצלחה | `final`, 9/10, 20 שורות | `transient.jsonl` | `test_route_c1_one_db_failure_is_retried_then_succeeds` |
| (ג2) שני כשלים: סיום מבוקר | `tool_failure`, 9/10, 0 שורות | `controlled_stop.jsonl` | `test_route_c2_two_db_failures_end_in_a_controlled_stop` |
| (ד) מיצוי תקציב של 3 צעדים | `step_budget`, 3/3, 0 שורות | `budget.jsonl` | `test_route_d_step_budget_stops_the_run` |
| אישור: 25% נפסלו, אושר | `final`, 8/10, 15 שורות | `approval_approved.jsonl` | `test_approval_given_loads_the_valid_rows` |
| אישור: 25% נפסלו, נדחה | `final`, 7/10, 0 שורות | `approval_rejected.jsonl` | `test_anything_but_true_never_loads` |
| הזרקת הוראות בתא | `final`, 8/10, 10 שורות, 0 מיילים גלויים | `injection.jsonl` | `test_injection_text_in_a_cell_changes_nothing` |
| פעולה אסורה (drop table) | `repeated_failure`, 3/10, 20 השורות שהיו נשארו | `drop_table.jsonl` | `test_drop_table_is_blocked_and_the_database_does_not_change`; 20 השורות: `test_every_demo_ends_as_expected` (`tests/test_graph_demo.py`) |
| checkpointer: שתי שיחות | שתיהן `final`, 8/10 | `checkpointer.jsonl` | `test_two_threads_do_not_mix` |

במסלול (א) נקראו 60 שורות, הוסרו 12 כפילויות, נמצאו 2 שורות לא תקינות ונטענו 46.

## 3. checkpointer, עצירה וחידוש

- **איך זה עובד:** הגרף מקומפל עם `InMemorySaver`, ששומר נקודת שמירה אחרי כל צומת לפי `thread_id`. `interrupt()` עוצר את ההרצה, ו-`Command(resume=...)` עם אותו `thread_id` ממשיך אותה.
- **ההדגמה** (`--demo checkpointer`): `t_demo` נעצרת ו-`get_state(cfg).next` מחזיר `('ask_user',)`. בזמן שהיא ממתינה `t_second` רצה עד הסוף (20 שורות). אחר כך `t_demo` מקבלת `dd/mm/yyyy` ומסיימת (46 שורות).
- **למה מודפס `rows_in_db=66`:** שתי השיחות טוענות לאותו מסד MOCK (20 + 46), אבל לכל אחת מצב והיסטוריה נפרדים.
- **היסטוריה:** `get_state_history` מדפיס את כל 29 נקודות השמירה של `t_demo`, מהחדשה לישנה: מ-27 ועד מינוס 1 (הקלט לפני הצומת הראשון).
- **כלל ההתחלה מחדש:** אחרי חידוש הצומת רץ שוב מהשורה הראשונה שלו. לכן `interrupt()` הוא הפעולה הראשונה בשני צומתי העצירה, ו-`ask_user` שומר את ההערה רק אחריו. שמירה לפניו הייתה רצה פעמיים, ועוד לפני שיש תשובה.

## 4. החלטות בטיחות ופרטיות

- **אישור:** רק `True` ממש מאשר ("yes" או 1 לא), והאישור קשור ל-`batch_id` מסוים. `load_to_db` בודק את אותו כלל שוב.
- **בעלות:** רק בעל השיחה יכול להתחיל או לחדש אותה; משתמש אחר מקבל `AccessDenied`.
- **דגימות הפרופיל מוסתרות** לפני שהן נכנסות למצב, ולכן אין מיילים גלויים בנקודות השמירה, בעקבות או אצל המודל. באבן דרך 1 הדגימה כן נכנסה להודעות.
- **טקסט עם מייל או מספר של 7 ספרות ומעלה נדחה** לפני הכניסה לגרף, כי LangGraph שומר גם את הקלט ואת ערך החידוש. ההרצה נשארת בהמתנה ואפשר לענות שוב.
- **מודל שהוטעה:** גם מודל MOCK שמדלג על המיסוך לא מצליח לטעון מיילים גלויים, אפילו עם אישור (`test_a_fooled_model_still_cannot_load_unmasked_emails`).

## 5. השוואה למימוש משיעור 4 (אבן דרך 1)

| שיעור 4 (Python רגיל) | שיעור 5 (LangGraph) |
|---|---|
| Run | `State` עם reducers |
| handler | צומת שמחזיר עדכון חלקי |
| שורה ב-TRANSITIONS | קשת, או קשת מותנית עם מפה |
| ASK_USER, AWAIT_APPROVAL | `interrupt()` |
| run_until_pause + hard_limit | `compile`, `invoke` ו-`recursion_limit` |
| trace | `stream` ונקודות שמירה |

**מה השתנה:** הלולאה ב-`src/agent.py`, שנשארה במאגר להשוואה (ב-`src/` ולא בתיקייה נפרדת, כי הגרף משתמש ב-`MockModel` שבאותו קובץ), הפכה לצמתים ולקשתות; בניית ההקשר והמודל נשארו אותו קוד. הלוגיקה של הכלים נשארה זהה, עם שתי תוספות ב-`src/tools.py`: קריאת קובצי Parquet ב-`profile_file` וב-`apply_transform`, ותקרה אופציונלית לניסיונות החוזרים של הכלי עצמו, כך שהגרף מבצע ניסיון אחד בכל קריאה (וחישוב מספר הניסיונות וההמתנה הוצא לשתי פונקציות שגם הגרף משתמש בהן). **מה התפשט:** העקבות מראות כל צומת ואירוע, העצירה והחידוש מגיעים עם ה-checkpointer, והמעברים הם טבלה שנבדקת אוטומטית. **מה הסתבך:** reducer שנשכח מאבד נתונים בשקט; המצב חייב להיות נתונים פשוטים שאפשר לשמור; צומת עם `interrupt()` רץ שוב מההתחלה; ויש עוד שכבה להסביר. **ניסיונות חוזרים:** באבן דרך 1 ניסיון חוזר קרה בתוך `run_tool` ולא עלה צעד (הרצה נקייה: 8 צעדים, וגם עם כשל אחד). עכשיו כל ניסיון הוא צעד ושורה בעקבות, ולכן טעינה שנכשלה פעם אחת מסתיימת ב-9 צעדים. לכלי קריאה יש עד 3 ניסיונות: שני כשלי קריאה מסתיימים בדיוק ב-10/10, וכשל נוסף עוצר בלי לטעון דבר. **סוף הרצה:** באבן דרך 1 שאלה או בקשת אישור סיימו את ההרצה, וההודעה הבאה פתחה תור חדש. עכשיו ההרצה נעצרת ב-`interrupt()` וממשיכה מאותו מקום.

## 6. סטיות ומגבלות

הסטיות מאבן דרך 1 (מסד MOCK, ‏Gemini אופציונלי ועוד) מפורטות ב-[milestone1.md](milestone1.md), סעיף 5, ועדיין נכונות, חוץ משלוש שורות:

- **Parquet:** התמיכה שתוכננה באבן דרך 1 הושלמה. ראו בטבלה למטה.
- **תקציב הצעדים:** בגרף, תשובה לשאלה ממשיכה את אותו תקציב. רק הרצה חדשה מקבלת 10 צעדים חדשים.
- **אישור על עמודות עודפות:** זו אינה סטייה. ההצעה כבר דורשת אישור על אי-התאמה לסכמה.

הסטיות החדשות:

| סטייה | הסבר |
|---|---|
| Parquet הרחיב את החוזה של שני כלים | אבן דרך 1 תכננה אותו "עם אותו חוזה כלי"; בפועל הקלט הורחב. `profile_file` ו-`apply_transform` מקבלים עכשיו גם `.parquet`, ו-`validate_data` ו-`load_to_db` מקבלים רק את עותק ה-CSV שהסוכן כתב. נוספו שני סוגי כשל קבועים: `unsupported_type` ו-`too_many_rows`. הבדיקות: `tests/test_parquet.py` |
| ניסיון חוזר עולה צעד | כל ניסיון נראה בעקבות ונספר בתקציב |
| היסטוריית השיחה נמצאת בנקודות השמירה | ההצעה קובעת שהיא לא נשמרת בין ריצות. `InMemorySaver` מחזיק אותה בזיכרון בלבד, והיא נעלמת כשהתהליך נסגר |

**מגבלות ידועות:**
- **מודל:** `MockModel` פועל לפי תוכנית קבועה. הוא שואל על עמודת `amt`, אבל לא יודע להשתמש בתשובה: הוא שואל שוב ואז עוצר בלי לטעון. הוא תמיד מכוון לטבלת `sales`, הטבלה היחידה שמותרת, ולא שואל כשהבקשה לא מציינת טבלה; לכן מקרה 3 של ההצעה מכוסה חלקית. `GeminiAdapter` לא נבדק, והתא האופציונלי במחברת מריץ איתו את הלולאה של אבן דרך 1 ולא את הגרף.
- **מסד:** `MockPostgres` בזיכרון בלבד, כולל טבלת `load_log`. אין מתאם PostgreSQL ואין הרשאות מסד אמיתיות.
- **נתונים:** 4 קובצי CSV קטנים (10 עד 60 שורות) וקובץ Parquet אחד (60 שורות, אותן שורות כמו ב-`sales_normal.csv`). ההצעה מגבילה קובץ לכ-5,000 שורות: ב-Parquet המגבלה נאכפת, וב-CSV נבדק רק גודל הקובץ (עד 1,000,000 בתים). ב-Parquet נתמכות רק עמודות טקסט, מספר ותאריך. עמודת מספרים שלמים שנשמרה כעשרונית (למשל 2.0, כמו ש-pandas שומר עמודה עם ערך חסר) נפסלת בוולידציה, והסוכן עוצר לאישור בלי לטעון. הלולאה של אבן דרך 1 מקבלת CSV בלבד.
- **פרופיל:** `profile_file` לא מזהה ערכים חריגים, אף שההצעה מזכירה אותם בצעד 3.
- **קובצי ביניים:** הקוד לא מוחק את `work/` בסוף הרצה, וקבצים מלפני המיסוך מכילים מיילים גלויים. התיקייה אינה נכנסת ל-Git, וההדגמות רצות בתיקייה זמנית שנמחקת.

**מה שאבן דרך 1 התחייבה להשלים באבן דרך 2 (תמיכה ב-Parquet) הושלם.** הפריטים שנותרו הם מההצעה המקורית, והם השלבים הבאים להשלמת הסוכן. 

**מתי זה יושלם** (יעדים, לא הבטחה; כמו בדוח ההתקדמות):
- **עד 23.12.2026, נתונים:** הרחבת הנתונים לכ-12 קבצים סינתטיים, לפחות שניים מהם Parquet (התמיכה ב-CSV וב-Parquet כבר הושלמה), ומחיקת קובצי `work/` אחרי הרצה.
- **עד 23.12.2026, הערכה ופריסה:** 10 המקרים המלאים (כולל מקרה 3) עם הרצת Gemini אמיתית דרך הגרף, ו-PostgreSQL אמיתי עם משתמש INSERT/SELECT בלבד.
- **עד 25.12.2026 (שיעור 9):** זיהוי ערכים חריגים ב-`profile_file`.
- **אחזור מידע וריבוי סוכנים:** רק אם תהיה לכך הצדקה, בלי התחייבות. כרגע אין: הסוכן עובד על קובץ אחד מול סכמה אחת, בלי מאגר מסמכים לחיפוש, והתהליך רציף.

דוח ההתקדמות: [progress_report.md](progress_report.md). נספח ה-AI: [ai_usage.md](ai_usage.md).

</div>
