use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

fn temp_dir(tag: &str) -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().subsec_nanos();
    let dir = std::env::temp_dir().join(format!(
        "sigma-backup-{tag}-{}-{nanos}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(p: &Path, text: &str) {
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, text).unwrap();
}

fn read(p: &Path) -> String {
    fs::read_to_string(p).unwrap()
}

/// A source folder with two files, and an empty destination.
fn setup(tag: &str) -> (PathBuf, BackupPlan) {
    let base = temp_dir(tag);
    let docs = base.join("Documents");
    write(&docs.join("letter.txt"), "dear sigma");
    write(&docs.join("taxes/2026.csv"), "1,2,3");
    let dest = base.join("usb");
    fs::create_dir_all(&dest).unwrap();
    (base, BackupPlan { sources: vec![docs], destination: dest })
}

fn backup(plan: &BackupPlan) -> PathBuf {
    plan.destination.join(ROOT_DIR).join("Documents")
}

/// Moves a file's modification time away, as an edit some seconds later would.
fn touch_later(p: &Path, secs: u64) {
    let t = fs::metadata(p).unwrap().modified().unwrap() + Duration::from_secs(secs);
    File::options().write(true).open(p).unwrap().set_modified(t).unwrap();
}

#[test]
fn first_run_copies_everything() {
    let (_base, plan) = setup("first");
    let s = back_up(&plan).unwrap();
    assert_eq!((s.added, s.replaced, s.unchanged), (2, 0, 0));
    assert!(s.failed.is_empty(), "{:?}", s.failed);
    assert_eq!(read(&backup(&plan).join("letter.txt")), "dear sigma");
    assert_eq!(read(&backup(&plan).join("taxes/2026.csv")), "1,2,3");
    assert!(s.message().starts_with("Backed up 2 new and 0 changed files"), "{}", s.message());
}

#[test]
fn later_runs_copy_only_what_changed() {
    let (_base, plan) = setup("incremental");
    back_up(&plan).unwrap();
    let again = back_up(&plan).unwrap();
    assert_eq!((again.added, again.replaced, again.unchanged), (0, 0, 2));
    assert!(again.message().starts_with("Everything was already backed up"));

    let docs = &plan.sources[0];
    write(&docs.join("letter.txt"), "dear sigma, again");
    touch_later(&docs.join("letter.txt"), 10);
    write(&docs.join("new.txt"), "new");
    let s = back_up(&plan).unwrap();
    assert_eq!((s.added, s.replaced, s.unchanged), (1, 1, 1));
    assert_eq!(read(&backup(&plan).join("letter.txt")), "dear sigma, again");
    let kept = plan.destination.join(ROOT_DIR).join(".sigma/versions").join(&s.run).join("Documents/letter.txt");
    assert_eq!(read(&kept), "dear sigma", "the replaced copy is kept");
}

#[test]
fn sources_are_never_changed_and_deleted_files_stay_backed_up() {
    let (_base, plan) = setup("readonly");
    back_up(&plan).unwrap();
    let docs = &plan.sources[0];
    fs::remove_file(docs.join("letter.txt")).unwrap();
    back_up(&plan).unwrap();
    assert_eq!(read(&backup(&plan).join("letter.txt")), "dear sigma");
    assert_eq!(read(&docs.join("taxes/2026.csv")), "1,2,3");
}

#[test]
fn undo_reverses_the_newest_run_only() {
    let (_base, plan) = setup("undo");
    back_up(&plan).unwrap();
    let docs = &plan.sources[0];
    write(&docs.join("letter.txt"), "edited");
    touch_later(&docs.join("letter.txt"), 10);
    write(&docs.join("photos/cat.jpg"), "meow");
    back_up(&plan).unwrap();

    let u = undo_last_backup(&plan.destination).unwrap();
    assert_eq!((u.removed, u.restored), (1, 1));
    assert!(u.failed.is_empty(), "{:?}", u.failed);
    assert_eq!(read(&backup(&plan).join("letter.txt")), "dear sigma", "the older copy is back");
    assert!(!backup(&plan).join("photos").exists(), "a folder the run made and left empty goes");
    assert_eq!(read(&docs.join("letter.txt")), "edited", "the source is untouched");

    // Then the first run, and then there is nothing left.
    let u = undo_last_backup(&plan.destination).unwrap();
    assert_eq!((u.removed, u.restored), (2, 0));
    assert!(!backup(&plan).exists());
    assert_eq!(undo_last_backup(&plan.destination), Err("there is no backup to undo".into()));
    assert_eq!(read(&docs.join("taxes/2026.csv")), "1,2,3");
}

#[test]
fn a_destination_inside_a_source_is_not_backed_up_into_itself() {
    let (base, mut plan) = setup("nested");
    plan.destination = plan.sources[0].join("backups");
    fs::create_dir_all(&plan.destination).unwrap();
    let s = back_up(&plan).unwrap();
    assert_eq!(s.added, 2);
    let s = back_up(&plan).unwrap();
    assert_eq!((s.added, s.unchanged), (0, 2));
    assert!(!backup(&plan).join("backups").exists());
    drop(base);
}

#[test]
fn bad_plans_are_refused_in_words() {
    let (base, plan) = setup("plans");
    let empty = BackupPlan { sources: vec![], ..plan.clone() };
    assert_eq!(back_up(&empty), Err("choose at least one folder to back up".into()));
    let relative = BackupPlan { sources: vec!["Documents".into()], ..plan.clone() };
    assert!(back_up(&relative).unwrap_err().contains("not a full path"));
    let unplugged = BackupPlan { destination: base.join("not-plugged-in"), ..plan.clone() };
    assert!(back_up(&unplugged).unwrap_err().contains("Is the drive connected?"));
    let inside = BackupPlan { sources: vec![plan.destination.join(ROOT_DIR).join("x")], ..plan.clone() };
    assert!(inside.validate().unwrap_err().contains("inside the backup itself"));
    let missing = BackupPlan { sources: vec![base.join("nope")], ..plan.clone() };
    assert_eq!(back_up(&missing), Err("none of the folders to back up are there".into()));
}

#[test]
fn a_missing_source_is_reported_but_the_rest_is_backed_up() {
    let (base, mut plan) = setup("partial");
    plan.sources.push(base.join("Pictures"));
    let s = back_up(&plan).unwrap();
    assert_eq!(s.added, 2);
    assert_eq!(s.failed.len(), 1);
    assert!(s.message().contains("1 could not be backed up"), "{}", s.message());
}

#[test]
fn sources_with_the_same_name_get_their_own_folders() {
    let base = temp_dir("labels");
    let (a, b) = (base.join("a/Documents"), base.join("b/Documents"));
    write(&a.join("x.txt"), "a");
    write(&b.join("x.txt"), "b");
    let dest = base.join("dest");
    fs::create_dir_all(&dest).unwrap();
    let plan = BackupPlan { sources: vec![a, b], destination: dest.clone() };
    back_up(&plan).unwrap();
    assert_eq!(read(&dest.join(ROOT_DIR).join("Documents/x.txt")), "a");
    assert_eq!(read(&dest.join(ROOT_DIR).join("Documents (2)/x.txt")), "b");
}

#[test]
fn a_plan_survives_saving_and_loading() {
    let (base, plan) = setup("save");
    let path = base.join("backup_plan.txt");
    assert_eq!(BackupPlan::load(&path), Ok(None));
    plan.save(&path).unwrap();
    assert_eq!(BackupPlan::load(&path), Ok(Some(plan.clone())));
    assert!(plan.describe().starts_with("back up "));
}

#[test]
fn a_tampered_journal_cannot_reach_outside_the_backup() {
    let (base, plan) = setup("tamper");
    let outside = base.join("precious.txt");
    write(&outside, "keep me");
    back_up(&plan).unwrap();
    let runs = plan.destination.join(ROOT_DIR).join(".sigma/runs");
    let log = fs::read_dir(&runs).unwrap().next().unwrap().unwrap().path();
    let mut text = read(&log);
    text = format!("added\t../../precious.txt\n{text}");
    fs::write(&log, text).unwrap();
    undo_last_backup(&plan.destination).unwrap();
    assert_eq!(read(&outside), "keep me");
}

#[test]
fn a_finished_backup_is_checked_file_by_file() {
    let (_base, plan) = setup("verify");
    let s = back_up(&plan).unwrap();
    assert!(verify(&plan, &s).is_empty(), "{:?}", verify(&plan, &s));
    // A copy that went missing, and a source that changed after it was copied, are found.
    fs::remove_file(backup(&plan).join("letter.txt")).unwrap();
    write(&plan.sources[0].join("taxes/2026.csv"), "1,2,3,4");
    touch_later(&plan.sources[0].join("taxes/2026.csv"), 30);
    let problems = verify(&plan, &s);
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems.iter().any(|(p, why)| p.ends_with("letter.txt") && why.contains("no copy")));
    assert!(problems.iter().any(|(p, why)| p.ends_with("2026.csv") && why.contains("differs")));
    // Running again repairs both, and the check agrees.
    let again = back_up(&plan).unwrap();
    assert!(verify(&plan, &again).is_empty());
}

#[test]
fn undo_takes_the_newest_of_runs_made_in_one_millisecond() {
    // Two runs in the same millisecond get ids `ms` and `ms-1`. `-` sorts before `.`, so a
    // plain sort of the log names put the second run first and undid the older one.
    let (_base, plan) = setup("same-ms");
    let first = back_up(&plan).unwrap().run;
    write(&plan.sources[0].join("letter.txt"), "edited");
    touch_later(&plan.sources[0].join("letter.txt"), 10);
    let second = back_up(&plan).unwrap().run;
    let meta = plan.destination.join(ROOT_DIR).join(META_DIR);
    for (dir, ext) in [("runs", ".log"), ("versions", "")] {
        let from = meta.join(dir).join(format!("{second}{ext}"));
        if from.exists() {
            fs::rename(&from, meta.join(dir).join(format!("{first}-1{ext}"))).unwrap();
        }
    }
    let u = undo_last_backup(&plan.destination).unwrap();
    assert_eq!(u.run, format!("{first}-1"));
    assert_eq!((u.removed, u.restored), (0, 1));
    assert_eq!(read(&backup(&plan).join("letter.txt")), "dear sigma");
    // Numbered runs also go by number, not by text: 10 after 9.
    let order = |names: &[&str]| {
        let mut logs: Vec<PathBuf> = names.iter().map(|n| PathBuf::from(format!("{n}.log"))).collect();
        logs.sort_by_key(|p| run_order(p));
        logs.iter().map(|p| p.file_stem().unwrap().to_str().unwrap().to_string()).collect::<Vec<_>>()
    };
    assert_eq!(order(&["005-10", "005-9", "005", "004-2", "006"]), ["004-2", "005", "005-9", "005-10", "006"]);
}
