//! Headless always-on Sigma node for a PC, home server or NAS: restores the local
//! skill store, seeds verified skills to the swarm and persists new ones 24/7. It also
//! keeps memories, reputations and learned weights in sync with the user's paired devices.

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use sigma_core::{commonsense, crypto, ActionManifest, ActionSpec, FactorStore, SigmaEngine};
use sigma_net::{EndpointId, SkillMeshNode};
use std::{path::PathBuf, sync::Arc};

mod telegram;

#[derive(Parser)]
#[command(version, about = "Headless Sigma skill-mesh node")]
struct Args {
    /// Directory holding sigma_memory.redb.
    #[arg(long, default_value = "./sigma-data")]
    data_dir: PathBuf,
    /// Swarm passphrase shared by your devices (and anyone you want to swap skills with).
    #[arg(long, default_value = "sigma-public")]
    swarm: String,
    /// EndpointId of a peer to join through (repeatable).
    #[arg(long = "bootstrap-peer")]
    bootstrap_peers: Vec<EndpointId>,
    /// Hex author pubkey of one of your own devices to trust fully (repeatable).
    #[arg(long = "trust-author")]
    trust_authors: Vec<String>,
    /// Print a single-use code another of your devices can pair with (valid 10 minutes).
    #[arg(long)]
    invite: bool,
    /// Pair with the device that printed this code (`sigma-daemon --invite` or the app).
    #[arg(long, value_name = "CODE")]
    pair: Option<String>,
    /// Hex author pubkey of a paired device to unpair, on all your devices (repeatable).
    #[arg(long, value_name = "HEX")]
    unpair: Vec<String>,
    /// Declare that REVERSE undoes ACTION, so the action can be undone (repeatable).
    /// Replaces the stored action rules when any rule flag is given.
    #[arg(long, value_name = "ACTION=REVERSE")]
    reversible: Vec<String>,
    /// Declare an action irreversible: it then always needs the user's confirmation (repeatable).
    #[arg(long, value_name = "ACTION")]
    irreversible: Vec<String>,
    /// Remove all stored action rules.
    #[arg(long)]
    clear_action_rules: bool,
    /// Write the restored factor graph to FILE and exit: Graphviz for `.dot`, JSON for
    /// `.json`, a self-contained interactive viewer for `.html`.
    #[arg(long, value_name = "FILE")]
    dump_graph: Option<PathBuf>,
    /// Trace message passing on the restored graph (each sweep's largest change and the
    /// messages that changed) and exit.
    #[arg(long)]
    trace_messages: bool,
    /// With --dump-graph or --serve-graph, keep internal variables (memories, models) in the
    /// picture.
    #[arg(long)]
    show_internal: bool,
    /// Serve a live view of the factor graph at this address (e.g. 127.0.0.1:7878): the page
    /// at `/` redraws as skills arrive and syncs change beliefs; `/graph.json` is the snapshot.
    #[arg(long, value_name = "ADDR")]
    serve_graph: Option<std::net::SocketAddr>,
    /// Ask the starting and imported knowledge a question in English (e.g. "where is Brenna Argall?"),
    /// print the answer and exit (repeatable).
    #[arg(long, value_name = "QUESTION")]
    ask: Vec<String>,
    /// Import an OWL 2 ontology (RDF/XML, Turtle, N-Triples, OWL/XML or functional syntax) to
    /// expand Sigma's knowledge: its classes, individuals and property assertions. It is kept
    /// in the store and reaches your paired devices (repeatable).
    #[arg(long, value_name = "FILE")]
    import_owl: Vec<PathBuf>,
    /// Forget an imported ontology, on all your devices (repeatable; see the names at startup).
    #[arg(long, value_name = "NAME")]
    forget_ontology: Vec<String>,
    /// Tell Sigma the facts, rules and routines in a text file, one per line or several per
    /// line (as AD-CASPAR's `feed()`). They are kept and reach your paired devices
    /// (repeatable).
    #[arg(long, value_name = "FILE")]
    tell_file: Vec<PathBuf>,
    /// Write everything told, and what follows from it, to FILE as a spreadsheet (CSV) and
    /// exit.
    #[arg(long, value_name = "FILE")]
    export_told: Option<PathBuf>,
    /// Start without the built-in knowledge (facts of the smem-question-answering,
    /// Soar-Lean-Agents and Rosie Soar agents).
    #[arg(long)]
    no_starting_knowledge: bool,
    /// Open an interactive console on the restored engine (run cycles, watch, inspect working
    /// memory, goals and candidates, explain choices; `help` lists the commands). Memories are
    /// saved on `quit`. The node does not join the swarm while the console is open.
    #[arg(long)]
    console: bool,
    /// Run a Telegram bot to tell Sigma facts and ask it questions from a chat, as AD-CASPAR's.
    /// FILE holds the bot token from @BotFather (or set SIGMA_TELEGRAM_TOKEN instead).
    #[arg(long, value_name = "FILE")]
    telegram_token_file: Option<PathBuf>,
    /// A Telegram chat id the bot answers (repeatable). Other chats are told their id.
    #[arg(long = "telegram-chat", value_name = "ID", allow_negative_numbers = true)]
    telegram_chats: Vec<i64>,
    /// Download ConceptNet 5.7's common-sense knowledge (about 500 MB, once; CC BY-SA 4.0) and
    /// keep its English part in DATA_DIR/commonsense.redb (about 65 MB). `--ask` then answers
    /// everyday questions ("what is a knife used for?", "can a poodle bark?").
    #[arg(long)]
    download_commonsense: bool,
    /// Like --download-commonsense, from a ConceptNet assertions file already on this device
    /// (conceptnet-assertions-5.7.0.csv.gz or the uncompressed .csv).
    #[arg(long, value_name = "FILE")]
    import_commonsense: Option<PathBuf>,
    /// Remove the common-sense knowledge from this device.
    #[arg(long)]
    forget_commonsense: bool,
    /// A goal to pursue (repeatable). It joins the goals synced from your other devices; while
    /// no skill leads from a goal to an action, the node asks the swarm for one. Kept, and it
    /// reaches your paired devices.
    #[arg(long, value_name = "GOAL")]
    goal: Vec<String>,
    /// Episodes this device keeps (default 1024). An always-on NAS can keep the whole history
    /// (up to 1048576) while phones keep the newest; the setting is saved with the memories.
    #[arg(long, value_name = "N")]
    episodic_capacity: Option<usize>,
}

/// Streams ConceptNet's dump to `part`, refusing anything longer than the official file
/// (its size and digest are checked again while it is read).
async fn download_conceptnet(part: &std::path::Path) -> Result<()> {
    use std::io::Write;
    let _ = rustls::crypto::ring::default_provider().install_default();
    let client = reqwest::Client::builder().user_agent(sigma_core::web::USER_AGENT).build()?;
    let mut response = client.get(commonsense::CONCEPTNET_URL).send().await?.error_for_status()?;
    if response.content_length().is_some_and(|n| n != commonsense::CONCEPTNET_BYTES) {
        return Err(anyhow!("ConceptNet download: the server offers a file of an unexpected size"));
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(part)?);
    let (mut got, mut shown) = (0u64, 0u64);
    while let Some(chunk) = response.chunk().await? {
        got += chunk.len() as u64;
        if got > commonsense::CONCEPTNET_BYTES {
            return Err(anyhow!("ConceptNet download: longer than the official file"));
        }
        out.write_all(&chunk)?;
        if got - shown >= 50 << 20 {
            shown = got;
            println!("Downloading ConceptNet: {} of {} MB", got >> 20, commonsense::CONCEPTNET_BYTES >> 20);
        }
    }
    out.flush()?;
    if got != commonsense::CONCEPTNET_BYTES {
        return Err(anyhow!("ConceptNet download: cut short at {got} bytes"));
    }
    Ok(())
}

/// Downloads ConceptNet's dump to DATA_DIR (or reads `file`), checks it, and writes the
/// common-sense store there (see `sigma_core::commonsense`).
async fn install_commonsense(dir: &std::path::Path, file: Option<&std::path::Path>) -> Result<()> {
    let downloaded = dir.join("conceptnet-assertions-5.7.0.csv.gz");
    let source = match file {
        Some(f) => f.to_path_buf(),
        None => {
            let part = dir.join("conceptnet-assertions-5.7.0.csv.gz.part");
            let fetched = download_conceptnet(&part).await;
            if fetched.is_err() {
                let _ = std::fs::remove_file(&part);
            }
            fetched?;
            std::fs::rename(&part, &downloaded)?;
            downloaded.clone()
        }
    };
    let total = std::fs::metadata(&source).with_context(|| format!("reading {}", source.display()))?.len();
    // A download must be the official dump, byte for byte; a file of the user's own is read
    // as it is (checked when it has the official size).
    let official = file.is_none() || total == commonsense::CONCEPTNET_BYTES;
    let expect = official.then_some((commonsense::CONCEPTNET_BYTES, commonsense::CONCEPTNET_BLAKE3));
    let gz = source.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let reader = std::fs::File::open(&source)?;
    println!("Reading {} …", source.display());
    let report = commonsense::import_conceptnet(
        reader,
        gz,
        &dir.join(commonsense::FILE_NAME),
        &commonsense::Limits::default(),
        expect,
        &mut |p| {
            if p.lines % 5_000_000 == 0 {
                println!("  {} of {} MB read, {} assertions kept", p.bytes >> 20, total >> 20, p.kept);
            }
            true
        },
    )
    .map_err(|e| anyhow!("common sense: {e}"))?;
    if file.is_none() {
        let _ = std::fs::remove_file(&downloaded);
    }
    println!("Installed common sense: {} concepts, {} assertions", report.concepts, report.edges);
    println!("{}", commonsense::ATTRIBUTION);
    Ok(())
}

/// The latest graph snapshot, as JSON, shared with the viewer's server thread.
type SharedGraph = Arc<std::sync::Mutex<String>>;

fn snapshot_json(engine: &SigmaEngine, show_internal: bool) -> String {
    let snapshot = engine.graph_snapshot();
    if show_internal { snapshot } else { snapshot.visible() }.to_json()
}

/// Graph viewer requests served at once; more wait for the listener.
const MAX_VIEWERS: usize = 8;
/// Longest request head the viewer reads.
const MAX_REQUEST_BYTES: u64 = 8 * 1024;
/// A viewer connection that sends or takes nothing for this long is dropped.
const VIEWER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Serves the live viewer at `/` and the latest snapshot at `/graph.json`, one request per
/// connection, each on a thread of its own (at most [`MAX_VIEWERS`] at once, each bounded in
/// size and time), so one slow or idle client does not stall the others.
fn serve_graph(addr: std::net::SocketAddr, graph: SharedGraph) -> Result<()> {
    let listener = std::net::TcpListener::bind(addr)?;
    println!("Graph viewer:        http://{addr}/");
    let busy = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            use std::sync::atomic::Ordering;
            // Wait for a free slot rather than open threads without bound.
            while busy.load(Ordering::Acquire) >= MAX_VIEWERS {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            busy.fetch_add(1, Ordering::AcqRel);
            let (graph, done) = (graph.clone(), busy.clone());
            let spawned = std::thread::Builder::new().name("graph-viewer".into()).spawn(move || {
                serve_viewer(&stream, &graph);
                done.fetch_sub(1, Ordering::AcqRel);
            });
            if spawned.is_err() {
                busy.fetch_sub(1, Ordering::AcqRel);
            }
        }
    });
    Ok(())
}

/// Answers one viewer request.
fn serve_viewer(stream: &std::net::TcpStream, graph: &SharedGraph) {
    use std::io::{BufRead, BufReader, Read, Write};
    let _ = stream.set_read_timeout(Some(VIEWER_TIMEOUT));
    let _ = stream.set_write_timeout(Some(VIEWER_TIMEOUT));
    let mut reader = BufReader::new(stream.take(MAX_REQUEST_BYTES));
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() || !line.ends_with('\n') {
        return;
    }
    let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
    let json = graph.lock().map(|g| g.clone()).unwrap_or_default();
    let (status, kind, body) = match path.as_str() {
        "/graph.json" => ("200 OK", "application/json", json),
        "/" | "/index.html" => {
            let page = sigma_core::inspect::live_viewer("graph.json", 1000, &json);
            ("200 OK", "text/html; charset=utf-8", page)
        }
        _ => ("404 Not Found", "text/plain", "not found".to_string()),
    };
    let mut out = stream;
    let _ = write!(
        out,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

/// Renders a graph snapshot in the format the file extension names.
fn render_graph(snapshot: &sigma_core::inspect::GraphSnapshot, path: &std::path::Path) -> Result<String> {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("dot" | "gv") => Ok(snapshot.to_dot()),
        Some("json") => Ok(snapshot.to_json()),
        Some("html" | "htm") => Ok(snapshot.to_html()),
        _ => Err(anyhow!("--dump-graph {}: use a .dot, .json or .html file", path.display())),
    }
}

/// Prints a message trace: one line per sweep, then the final beliefs.
fn print_trace(trace: &sigma_core::inspect::MessageTrace) {
    for (i, sweep) in trace.sweeps.iter().enumerate() {
        println!("sweep {:>3}: delta {:.2e}, {} message(s) changed", i + 1, sweep.delta, sweep.changed.len());
        for m in &sweep.changed {
            let values: Vec<String> = m.message.iter().map(|x| format!("{x:.3}")).collect();
            println!("    {} -> {}: [{}]", m.skill, m.variable, values.join(", "));
        }
    }
    println!("{} after {} sweep(s)", if trace.converged { "converged" } else { "stopped" }, trace.sweeps.len());
    for (name, belief) in &trace.beliefs {
        let values: Vec<String> = belief.iter().map(|x| format!("{x:.3}")).collect();
        println!("  {name}: [{}]", values.join(", "));
    }
}

/// First wait before the same impasse is asked again (within `sigma_net::IMPASSE_TTL`, so
/// it stays open for answers while the swarm is asked).
const FIRST_ASK_PAUSE: std::time::Duration = std::time::Duration::from_secs(45);
/// Longest wait between asks about an impasse nobody answers.
const MAX_ASK_PAUSE: std::time::Duration = std::time::Duration::from_secs(30 * 60);
/// How often the node looks for an impasse on the user's goals.
const SEEK_EVERY: std::time::Duration = std::time::Duration::from_secs(15);

/// Asks the swarm for skills toward the user's goals. The goals come from the user's paired
/// devices (or `--goal`); when the first open one has no chain of skills to an action, that
/// impasse is broadcast, which also opens the node to answers confined to it. A new impasse
/// is asked about at once; the same one again after a pause that doubles each time.
struct Seeker {
    last: Option<sigma_core::ImpasseEvent>,
    next: std::time::Instant,
    pause: std::time::Duration,
}

impl Seeker {
    fn new() -> Self {
        Self { last: None, next: std::time::Instant::now(), pause: FIRST_ASK_PAUSE }
    }

    async fn seek(&mut self, engine: &SigmaEngine, node: &SkillMeshNode) {
        let Some((impasse, new)) = self.due(engine.detect_structural_impasse(), std::time::Instant::now()) else {
            return;
        };
        if new {
            println!("asking the swarm how to reach {} (for goal {})", impasse.missing_predicate, impasse.goal);
        }
        if let Err(e) = node.broadcast_impasse(impasse).await {
            eprintln!("asking the swarm: {e}");
        }
    }

    /// The impasse to ask about now, if any, and whether it is a new one.
    fn due(
        &mut self,
        impasse: Option<sigma_core::ImpasseEvent>,
        now: std::time::Instant,
    ) -> Option<(sigma_core::ImpasseEvent, bool)> {
        let Some(impasse) = impasse else {
            self.last = None;
            return None;
        };
        let again = self.last.as_ref() == Some(&impasse);
        if again && now < self.next {
            return None;
        }
        self.pause = if again { (self.pause * 2).min(MAX_ASK_PAUSE) } else { FIRST_ASK_PAUSE };
        self.next = now + self.pause;
        self.last = Some(impasse.clone());
        Some((impasse, !again))
    }
}

/// Builds the action specs given on the command line.
fn action_specs(args: &Args) -> Result<Vec<ActionSpec>> {
    let mut specs = Vec::new();
    for rule in &args.reversible {
        let (action, reverse) =
            rule.split_once('=').ok_or_else(|| anyhow!("--reversible {rule}: expected ACTION=REVERSE"))?;
        specs.push(ActionSpec::reversible(action.trim(), reverse.trim()));
    }
    specs.extend(args.irreversible.iter().map(|a| ActionSpec::irreversible(a.trim())));
    Ok(specs)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.data_dir)?;
    let store = Arc::new(FactorStore::open(args.data_dir.join("sigma_memory.redb")).map_err(|e| anyhow!(e))?);
    let identity = store.load_or_create_identity().map_err(|e| anyhow!(e))?;
    for hex in &args.trust_authors {
        store
            .set_trusted_peer(&crypto::pubkey_from_hex(hex).map_err(|e| anyhow!("--trust-author {hex}: {e}"))?)
            .map_err(|e| anyhow!(e))?;
    }
    for hex in &args.unpair {
        let key = crypto::pubkey_from_hex(hex).map_err(|e| anyhow!("--unpair {hex}: {e}"))?;
        store.unpair_device(&key).map_err(|e| anyhow!(e))?;
    }

    if args.clear_action_rules || !args.reversible.is_empty() || !args.irreversible.is_empty() {
        let version = store.load_action_manifest().map_err(|e| anyhow!(e))?.map_or(1, |m| m.version + 1);
        let manifest = ActionManifest::signed(&identity, version, action_specs(&args)?);
        store.save_action_manifest(&manifest).map_err(|e| anyhow!("action rules: {e}"))?;
    }
    let rules = store.load_action_manifest().map_err(|e| anyhow!(e))?.map(|m| m.specs).unwrap_or_default();
    println!("Action rules:        {}", rules.len());
    for r in &rules {
        match &r.reverse {
            Some(rev) => println!("  {} (undo: {rev})", r.action),
            None if r.irreversible => println!("  {} (irreversible: needs confirmation)", r.action),
            None => println!("  {}", r.action),
        }
    }

    for path in &args.import_owl {
        let source = std::fs::read(path).map_err(|e| anyhow!("--import-owl {}: {e}", path.display()))?;
        let source = String::from_utf8_lossy(&source);
        let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("ontology");
        let (ontology, format) = sigma_core::owl::parse_ontology(&source, file)
            .map_err(|e| anyhow!("--import-owl {}: {e}", path.display()))?;
        // Every part must compile before it is kept.
        ontology.knowledge().map_err(|e| anyhow!("--import-owl {}: {e}", path.display()))?;
        store.save_ontology(&ontology).map_err(|e| anyhow!("--import-owl {}: {e}", path.display()))?;
        let s = ontology.summary();
        println!(
            "Imported \"{}\" ({}): {} classes, {} individuals, {} facts",
            s.name,
            format.name(),
            s.classes,
            s.individuals,
            s.facts
        );
    }
    for name in &args.forget_ontology {
        if !store.delete_ontology(name).map_err(|e| anyhow!(e))? {
            return Err(anyhow!("--forget-ontology {name}: no imported ontology has that name"));
        }
        println!("Forgot \"{name}\"");
    }

    let commonsense_path = args.data_dir.join(commonsense::FILE_NAME);
    if args.forget_commonsense && commonsense_path.exists() {
        std::fs::remove_file(&commonsense_path)?;
        println!("Forgot the common-sense knowledge");
    }
    if args.download_commonsense || args.import_commonsense.is_some() {
        install_commonsense(&args.data_dir, args.import_commonsense.as_deref()).await?;
    }

    let mut engine = SigmaEngine::new();
    let restored = store.restore_engine(&mut engine).map_err(|e| anyhow!(e))?;
    if commonsense_path.exists() {
        let cs = commonsense::Store::open(&commonsense_path, commonsense::Limits::default().cache_bytes)
            .map_err(|e| anyhow!(e))?;
        println!("Common sense:        {} concepts, {} assertions ({})", cs.concepts(), cs.edges(), cs.source());
        engine.set_commonsense(Some(Arc::new(cs)));
    }
    let docs_path = args.data_dir.join(sigma_core::docs::FILE_NAME);
    if docs_path.exists() {
        let d = sigma_core::docs::Store::open(&docs_path).map_err(|e| anyhow!(e))?;
        println!("Documentation:       {} topics ({})", d.topics(), d.langs().join(", "));
        engine.set_docs(Some(Arc::new(d)));
    }
    // The user's goals, from this or a paired device.
    engine.goal_stack = store.load_goal_stack().map_err(|e| anyhow!(e))?;
    engine.preferences = store.load_preferences().map_err(|e| anyhow!(e))?;
    if !args.goal.is_empty() {
        for goal in args.goal.iter().map(|g| g.trim()).filter(|g| !g.is_empty()) {
            engine.push_goal(goal);
        }
        store.save_goal_stack(&engine.goal_stack).map_err(|e| anyhow!(e))?;
    }
    if let Some(n) = args.episodic_capacity {
        engine.episodic.set_capacity(n);
        store.save_memories(&engine).map_err(|e| anyhow!(e))?;
        println!("Episodic capacity:   {}", engine.episodic.capacity());
    }
    if !args.no_starting_knowledge {
        // Built in, signed by this node at every start: never stored, synced or offered.
        engine.install_starting_knowledge(&identity).map_err(|e| anyhow!("starting knowledge: {e}"))?;
    }
    // Imported by the user (here or on a paired device), signed by this node at every start.
    for (name, e) in store.install_ontologies(&mut engine).map_err(|e| anyhow!(e))? {
        eprintln!("skipping ontology {name}: {e}");
    }
    // Told in plain English (here or on a paired device; see sigma_core::told).
    for (sentence, e) in engine.load_told(&store.load_told().map_err(|e| anyhow!(e))?) {
        eprintln!("skipping told sentence \"{sentence}\": {e}");
    }
    // Said in conversation (see sigma_core::conversation).
    engine.load_said(&store.load_said().map_err(|e| anyhow!(e))?);
    // Answers looked up on the web (here or on a paired device; see sigma_core::web).
    engine.load_learned(&store.load_learned().map_err(|e| anyhow!(e))?);
    // Facts added to the installed knowledge bases (see sigma_core::activation).
    store.restore_facts(&mut engine, &identity).map_err(|e| anyhow!(e))?;
    for path in &args.tell_file {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let (mut told, mut failed) = (0, 0);
        for sentence in sigma_core::told::split_sentences(&text) {
            match engine.tell(&sentence) {
                Ok(_) => {
                    let kept = engine.told().entries().last().map(|e| e.sentence.clone()).unwrap_or_default();
                    store.save_told(&kept).map_err(|e| anyhow!(e))?;
                    told += 1;
                }
                Err(e) => {
                    failed += 1;
                    eprintln!("not understood: \"{sentence}\": {e}");
                }
            }
        }
        println!("Told from {}: {told} sentence(s), {failed} not understood", path.display());
    }
    println!("Told sentences:      {}", engine.told().entries().len());
    if let Some(path) = &args.export_told {
        std::fs::write(path, engine.told().to_csv())?;
        println!("Wrote {} told sentence(s) to {}", engine.told().entries().len(), path.display());
        return Ok(());
    }
    let ontologies = engine.ontologies();
    println!("Ontologies:          {}", ontologies.len());
    for o in ontologies {
        let s = o.ontology.summary();
        println!("  \"{}\": {} classes, {} individuals, {} facts", s.name, s.classes, s.individuals, s.facts);
    }
    if !args.ask.is_empty() {
        for q in &args.ask {
            println!("{}", engine.answer_text(q).unwrap_or_else(|| format!("I don't know: {q}")));
        }
        return Ok(());
    }
    if args.dump_graph.is_some() || args.trace_messages {
        if let Some(path) = &args.dump_graph {
            let snapshot = engine.graph_snapshot();
            let snapshot = if args.show_internal { snapshot } else { snapshot.visible() };
            std::fs::write(path, render_graph(&snapshot, path)?)?;
            println!(
                "Wrote {} variable(s) and {} factor(s) to {}",
                snapshot.variables.len(),
                snapshot.factors.len(),
                path.display()
            );
        }
        if args.trace_messages {
            print_trace(&engine.trace_messages());
        }
        return Ok(());
    }
    if args.console {
        use std::io::{BufRead, Write};
        let mut console = sigma_core::console::Console::new();
        println!("Sigma console. Type `help` for commands, `quit` to save and leave.");
        let stdin = std::io::stdin();
        loop {
            print!("sigma> ");
            std::io::stdout().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 || matches!(line.trim(), "quit" | "exit" | "q") {
                break;
            }
            print!("{}", console.execute(&mut engine, &line));
        }
        store.save_memories(&engine).map_err(|e| anyhow!(e))?;
        store.save_goal_stack(&engine.goal_stack).map_err(|e| anyhow!(e))?;
        return Ok(());
    }
    let graph: SharedGraph = Arc::new(std::sync::Mutex::new(snapshot_json(&engine, args.show_internal)));
    if let Some(addr) = args.serve_graph {
        serve_graph(addr, graph.clone())?;
    }
    let refresh = |engine: &SigmaEngine| {
        if args.serve_graph.is_some() {
            if let Ok(mut g) = graph.lock() {
                *g = snapshot_json(engine, args.show_internal);
            }
        }
    };
    let token = match &args.telegram_token_file {
        Some(path) => Some(std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?),
        None => std::env::var("SIGMA_TELEGRAM_TOKEN").ok().filter(|t| !t.trim().is_empty()),
    };
    let bot = token.map(|t| telegram::Bot::new(&t, args.telegram_chats.iter().copied())).transpose()?;
    let (_no_bot, mut messages) = tokio::sync::mpsc::channel::<telegram::Incoming>(1);
    if let Some(bot) = &bot {
        println!("Telegram bot:        @{} ({} allowed chat(s))", bot.username().await?, args.telegram_chats.len());
        messages = bot.spawn_poller();
    }
    let mut node = SkillMeshNode::spawn(&args.swarm, args.bootstrap_peers, store.clone()).await?;
    // Ground chunks describe the user's own situations: they stay on the user's devices.
    for skill in restored.iter().filter(|s| sigma_core::substate::offered_to_peers(s)).cloned() {
        node.publish_local_skill(skill)?;
    }
    println!("EndpointId:          {}", node.node_id());
    println!("Author Pubkey (hex): {}", crypto::to_hex(&identity.author_pubkey()));
    if let Some(code) = &args.pair {
        let device = node.pair(code).await?;
        println!("Paired with device {device}");
    }
    let devices = store.paired_devices().map_err(|e| anyhow!(e))?;
    println!("Paired devices:      {}", devices.len());
    for d in &devices {
        println!("  {}", crypto::to_hex(d));
    }
    if args.invite {
        println!("Pairing code:        {}", node.pairing_code());
    }
    println!("Restored {} skill(s); seeding swarm \"{}\". Ctrl+C to stop.", restored.len(), args.swarm);
    let reached = node.sync_now().await;
    if !devices.is_empty() {
        println!("synced with {reached}/{} paired device(s)", devices.len());
    }
    println!("Goals:               {}", engine.goal_stack.len());
    let mut seeker = Seeker::new();
    let mut seek_tick = tokio::time::interval(SEEK_EVERY);
    let mut strangers = telegram::Strangers::default();

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = seek_tick.tick() => seeker.seek(&engine, &node).await,
            Some(skill) = node.downloaded_skills.recv() => {
                // Already checked by sigma-net (an answer to an open impasse, from an admitted
                // author, under a name no other author holds); compile checks it again.
                let held = store.skill_author(&skill.skill_name).map_err(|e| anyhow!(e))?;
                if held.is_some_and(|a| a != skill.author_pubkey) {
                    eprintln!("skipping skill {}: the name is another author's", skill.skill_name);
                    continue;
                }
                if let Err(e) = engine.compile_skill(skill.clone()) {
                    eprintln!("skipping skill {}: {e}", skill.skill_name);
                    continue;
                }
                store.save_skill(&skill).map_err(|e| anyhow!(e))?;
                println!("learned {} v{} from {}", skill.skill_name, skill.version, &crypto::to_hex(&skill.author_pubkey)[..12]);
                refresh(&engine);
                node.publish_local_skill(skill)?;
                // The chain may now reach further, to the next missing link.
                seeker.seek(&engine, &node).await;
            }
            Some(report) = node.synced.recv() => {
                let compiled = store.refresh_engine(&mut engine, &report).map_err(|e| anyhow!(e))?;
                for skill in compiled.into_iter().filter(sigma_core::substate::offered_to_peers) {
                    node.publish_local_skill(skill)?;
                }
                // Skills a paired device deleted or quarantined are no longer offered.
                node.retain_offered(|s| {
                    engine.skills().iter().any(|e| e.skill_name == s.skill_name && e.author_pubkey == s.author_pubkey)
                });
                refresh(&engine);
                seeker.seek(&engine, &node).await;
                let from = &crypto::to_hex(&report.from)[..12];
                println!("synced {} change(s) from device {from}", report.changed.len() + report.memories_changed as usize);
            }
            Some(message) = messages.recv() => {
                let Some(bot) = bot.clone() else { continue };
                let text = if bot.allows(message.chat) {
                    telegram::reply(&mut engine, &store, &message.text)
                } else if strangers.should_tell(message.chat, std::time::Instant::now()) {
                    println!("Telegram chat {} is not allowed (--telegram-chat {0} allows it)", message.chat);
                    telegram::not_allowed(message.chat)
                } else {
                    continue;
                };
                tokio::spawn(async move {
                    if let Err(e) = bot.send(message.chat, &text).await {
                        eprintln!("{e}");
                    }
                });
            }
        }
    }
    println!("shutting down");
    node.shutdown().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use sigma_core::{ImpasseEvent, PredicateRole};
    use std::time::{Duration, Instant};

    fn impasse(missing: &str) -> Option<ImpasseEvent> {
        Some(ImpasseEvent { goal: "g".into(), missing_predicate: missing.into(), role: PredicateRole::Subgoal })
    }

    #[test]
    fn a_new_impasse_is_asked_at_once_and_the_same_one_ever_less_often() {
        let mut seeker = Seeker::new();
        let t = Instant::now();
        assert_eq!(seeker.due(impasse("a"), t), Some((impasse("a").unwrap(), true)));
        assert_eq!(seeker.due(impasse("a"), t + Duration::from_secs(10)), None);
        // Still within the impasse's time open for answers.
        assert!(FIRST_ASK_PAUSE < sigma_net::IMPASSE_TTL);
        assert_eq!(seeker.due(impasse("a"), t + FIRST_ASK_PAUSE), Some((impasse("a").unwrap(), false)));
        assert_eq!(seeker.due(impasse("a"), t + FIRST_ASK_PAUSE * 2), None);
        assert!(seeker.due(impasse("a"), t + FIRST_ASK_PAUSE * 3).is_some());
        // A skill arrived and the chain stops at the next link: asked at once.
        assert_eq!(seeker.due(impasse("b"), t + FIRST_ASK_PAUSE * 3), Some((impasse("b").unwrap(), true)));
        // The pause stops growing.
        let mut at = t + FIRST_ASK_PAUSE * 3;
        for _ in 0..20 {
            at += MAX_ASK_PAUSE;
            assert!(seeker.due(impasse("b"), at).is_some());
        }
        assert_eq!(seeker.pause, MAX_ASK_PAUSE);
        // Nothing missing: nothing to ask, and a later impasse is new again.
        assert_eq!(seeker.due(None, at), None);
        assert_eq!(seeker.due(impasse("b"), at), Some((impasse("b").unwrap(), true)));
    }
}
