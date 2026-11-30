//! Reading folder names from disk.

use crate::folders::{describe, find_named, folder_request, FolderRequest, Known, Place};
use std::path::PathBuf;

fn req(text: &str) -> Option<FolderRequest> {
    folder_request(text)
}

#[test]
fn folder_requests_are_read() {
    let known = |k, only_folders| Some(FolderRequest { place: Place::Known(k), only_folders });
    assert_eq!(
        req("Can you read the folder names?"),
        Some(FolderRequest { place: Place::OnScreen, only_folders: true })
    );
    assert_eq!(req("what folders are on my desktop?"), known(Known::Desktop, true));
    assert_eq!(req("list my documents folder"), known(Known::Documents, false));
    assert_eq!(req("What's in my Downloads?"), known(Known::Downloads, false));
    assert_eq!(req("what files are on the desktop"), known(Known::Desktop, false));
    assert_eq!(
        req("what is in my Projects folder?"),
        Some(FolderRequest { place: Place::Named("Projects".into()), only_folders: false })
    );
    assert_eq!(
        req(r"list the folders in C:\Users\me\Code"),
        Some(FolderRequest { place: Place::Path(PathBuf::from(r"C:\Users\me\Code")), only_folders: true })
    );
    for not in ["back up my files", "open notepad", "what is a fork", "double click the folder", "is the NAS mounted"] {
        assert_eq!(req(not), None, "{not}");
    }
}

#[test]
fn folders_are_described_by_name() {
    let dir = std::env::temp_dir().join(format!("sigma-folders-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["Projects", "archive", ".git"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    for f in ["notes.txt", "Notepad.lnk", "desktop.ini"] {
        std::fs::write(dir.join(f), "x").unwrap();
    }
    assert_eq!(
        describe(&dir, "your desktop", false).unwrap(),
        "On your desktop there are 2 folders: archive, Projects. And 2 files: Notepad, notes.txt."
    );
    assert_eq!(
        describe(&dir, "your desktop", true).unwrap(),
        "On your desktop there are 2 folders: archive, Projects. There are also 2 files."
    );
    assert_eq!(find_named("projects", std::slice::from_ref(&dir)), Some(dir.join("Projects")));
    assert!(describe(&dir.join("missing"), "it", true).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn screen_requests_are_read_and_said() {
    use crate::folders::{describe_screen, screen_request};
    for yes in ["What is on the screen?", "read the screen", "what can you see", "What's in this window?"] {
        assert!(screen_request(yes), "{yes}");
    }
    for no in ["what is a fork", "open notepad", "list my documents folder"] {
        assert!(!screen_request(no), "{no}");
    }
    let items = vec![
        ("Projects".to_string(), "item".to_string()),
        ("Save".to_string(), "button".to_string()),
        ("Projects".to_string(), "item".to_string()),
        ("Notes".to_string(), "item".to_string()),
    ];
    assert_eq!(describe_screen(&items, true), "On the screen I see: Projects, Notes.");
    assert_eq!(
        describe_screen(&items, false),
        "On the screen I see: Projects, Notes. And these controls: Save (button)."
    );
    assert_eq!(describe_screen(&[], false), "I don't see anything with a name on the screen.");
}
