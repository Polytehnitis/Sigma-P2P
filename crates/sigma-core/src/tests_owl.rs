//! Importing OWL 2 ontologies, in every serialization, and answering from them.

use super::*;
use crate::owl::*;

const TURTLE: &str = r##"
@prefix : <http://example.org/food#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<http://example.org/food> a owl:Ontology ; rdfs:label "Food and places" .

:Food a owl:Class .
:Pizza a owl:Class ; rdfs:subClassOf :Food .
:NamedPizza a owl:Class ; rdfs:subClassOf :Pizza .
:Margherita a owl:Class ;
    rdfs:subClassOf :NamedPizza ,
        [ a owl:Restriction ; owl:onProperty :hasTopping ; owl:someValuesFrom :MozzarellaTopping ] ;
    rdfs:label "Margherita"@en , "Margherita"@it ;
    rdfs:comment "A pizza with only tomato and mozzarella"@en .
:American a owl:Class ; rdfs:subClassOf :NamedPizza .
:Topping a owl:Class ; rdfs:subClassOf :Food .
:CheeseTopping a owl:Class ; rdfs:subClassOf :Topping .
:MozzarellaTopping a owl:Class ; rdfs:subClassOf :CheeseTopping .
:Country a owl:Class .
:City a owl:Class .
:hasTopping a owl:ObjectProperty .
:hasCapital a owl:ObjectProperty .
:population a owl:DatatypeProperty .

:TonightsPizza a owl:NamedIndividual , :Margherita ; :hasTopping :Mozz1 .
:Mozz1 a owl:NamedIndividual , :MozzarellaTopping .
:France a owl:NamedIndividual , :Country ;
    rdfs:label "France"@en , "Frankreich"@de ;
    :hasCapital :Paris .
:Paris a owl:NamedIndividual , :City ; :population "2100000"^^xsd:integer .
"##;

const RDF_XML: &str = r##"<?xml version="1.0"?>
<!DOCTYPE rdf:RDF [
    <!ENTITY food "http://example.org/food#" >
    <!ENTITY xsd "http://www.w3.org/2001/XMLSchema#" >
    <!ENTITY owl "http://www.w3.org/2002/07/owl#" >
]>
<rdf:RDF xmlns="http://example.org/food#"
     xml:base="http://example.org/food"
     xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:owl="http://www.w3.org/2002/07/owl#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
    <owl:Ontology rdf:about="http://example.org/food">
        <rdfs:label>Food and places</rdfs:label>
    </owl:Ontology>
    <owl:ObjectProperty rdf:about="&food;hasTopping"/>
    <owl:ObjectProperty rdf:about="&food;hasCapital"/>
    <owl:DatatypeProperty rdf:about="&food;population"/>
    <owl:Class rdf:about="&food;Food"/>
    <owl:Class rdf:about="&food;Pizza"><rdfs:subClassOf rdf:resource="&food;Food"/></owl:Class>
    <owl:Class rdf:ID="NamedPizza"><rdfs:subClassOf rdf:resource="#Pizza"/></owl:Class>
    <owl:Class rdf:about="#Margherita">
        <rdfs:subClassOf rdf:resource="#NamedPizza"/>
        <rdfs:subClassOf>
            <owl:Restriction>
                <owl:onProperty rdf:resource="#hasTopping"/>
                <owl:someValuesFrom rdf:resource="#MozzarellaTopping"/>
            </owl:Restriction>
        </rdfs:subClassOf>
        <rdfs:label xml:lang="en">Margherita</rdfs:label>
        <rdfs:label xml:lang="it">Margherita</rdfs:label>
        <rdfs:comment xml:lang="en">A pizza with only tomato and mozzarella</rdfs:comment>
    </owl:Class>
    <owl:Class rdf:about="#American"><rdfs:subClassOf rdf:resource="#NamedPizza"/></owl:Class>
    <owl:Class rdf:about="#Topping"><rdfs:subClassOf rdf:resource="#Food"/></owl:Class>
    <owl:Class rdf:about="#CheeseTopping"><rdfs:subClassOf rdf:resource="#Topping"/></owl:Class>
    <owl:Class rdf:about="#MozzarellaTopping"><rdfs:subClassOf rdf:resource="#CheeseTopping"/></owl:Class>
    <owl:Class rdf:about="#Country"/>
    <owl:Class rdf:about="#City"/>
    <owl:NamedIndividual rdf:about="#TonightsPizza">
        <rdf:type rdf:resource="#Margherita"/>
        <hasTopping rdf:resource="#Mozz1"/>
    </owl:NamedIndividual>
    <MozzarellaTopping rdf:about="#Mozz1"><rdf:type rdf:resource="&owl;NamedIndividual"/></MozzarellaTopping>
    <owl:NamedIndividual rdf:about="#France">
        <rdf:type rdf:resource="#Country"/>
        <rdfs:label xml:lang="en">France</rdfs:label>
        <rdfs:label xml:lang="de">Frankreich</rdfs:label>
        <hasCapital>
            <owl:NamedIndividual rdf:about="#Paris">
                <rdf:type rdf:resource="#City"/>
                <population rdf:datatype="&xsd;integer">2100000</population>
            </owl:NamedIndividual>
        </hasCapital>
    </owl:NamedIndividual>
</rdf:RDF>
"##;

const FUNCTIONAL: &str = r##"
Prefix(:=<http://example.org/food#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)
Prefix(xsd:=<http://www.w3.org/2001/XMLSchema#>)

Ontology(<http://example.org/food>
    Annotation(rdfs:label "Food and places")
    Declaration(Class(:Food))
    Declaration(Class(:Pizza))
    Declaration(Class(:NamedPizza))
    Declaration(Class(:Margherita))
    Declaration(Class(:American))
    Declaration(Class(:Topping))
    Declaration(Class(:CheeseTopping))
    Declaration(Class(:MozzarellaTopping))
    Declaration(Class(:Country))
    Declaration(Class(:City))
    Declaration(ObjectProperty(:hasTopping))
    Declaration(ObjectProperty(:hasCapital))
    Declaration(DataProperty(:population))
    Declaration(NamedIndividual(:TonightsPizza))
    Declaration(NamedIndividual(:Mozz1))
    Declaration(NamedIndividual(:France))
    Declaration(NamedIndividual(:Paris))
    SubClassOf(:Pizza :Food)
    SubClassOf(:NamedPizza :Pizza)
    SubClassOf(Annotation(rdfs:comment "an axiom annotation") :Margherita :NamedPizza)
    SubClassOf(:Margherita ObjectSomeValuesFrom(:hasTopping :MozzarellaTopping))
    SubClassOf(:American :NamedPizza)
    SubClassOf(:Topping :Food)
    SubClassOf(:CheeseTopping :Topping)
    SubClassOf(:MozzarellaTopping :CheeseTopping)
    AnnotationAssertion(rdfs:label :Margherita "Margherita"@en)
    AnnotationAssertion(rdfs:label :Margherita "Margherita"@it)
    AnnotationAssertion(rdfs:comment :Margherita "A pizza with only tomato and mozzarella"@en)
    ClassAssertion(:Margherita :TonightsPizza)
    ClassAssertion(:MozzarellaTopping :Mozz1)
    ClassAssertion(:Country :France)
    ClassAssertion(:City :Paris)
    ObjectPropertyAssertion(:hasTopping :TonightsPizza :Mozz1)
    ObjectPropertyAssertion(:hasCapital :France :Paris)
    DataPropertyAssertion(:population :Paris "2100000"^^xsd:integer)
    AnnotationAssertion(rdfs:label :France "France"@en)
    AnnotationAssertion(rdfs:label :France "Frankreich"@de)
)
"##;

const OWL_XML: &str = r##"<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#"
     xml:base="http://example.org/food"
     ontologyIRI="http://example.org/food">
    <Prefix name="" IRI="http://example.org/food#"/>
    <Prefix name="rdfs" IRI="http://www.w3.org/2000/01/rdf-schema#"/>
    <Prefix name="xsd" IRI="http://www.w3.org/2001/XMLSchema#"/>
    <Annotation>
        <AnnotationProperty abbreviatedIRI="rdfs:label"/>
        <Literal>Food and places</Literal>
    </Annotation>
    <Declaration><Class IRI="#Food"/></Declaration>
    <Declaration><Class IRI="#Pizza"/></Declaration>
    <Declaration><Class IRI="#NamedPizza"/></Declaration>
    <Declaration><Class IRI="#Margherita"/></Declaration>
    <Declaration><Class IRI="#American"/></Declaration>
    <Declaration><Class IRI="#Topping"/></Declaration>
    <Declaration><Class IRI="#CheeseTopping"/></Declaration>
    <Declaration><Class abbreviatedIRI=":MozzarellaTopping"/></Declaration>
    <Declaration><Class IRI="#Country"/></Declaration>
    <Declaration><Class IRI="#City"/></Declaration>
    <Declaration><ObjectProperty IRI="#hasTopping"/></Declaration>
    <Declaration><ObjectProperty IRI="#hasCapital"/></Declaration>
    <Declaration><DataProperty IRI="#population"/></Declaration>
    <Declaration><NamedIndividual IRI="#TonightsPizza"/></Declaration>
    <Declaration><NamedIndividual IRI="#Mozz1"/></Declaration>
    <Declaration><NamedIndividual IRI="#France"/></Declaration>
    <Declaration><NamedIndividual IRI="#Paris"/></Declaration>
    <SubClassOf><Class IRI="#Pizza"/><Class IRI="#Food"/></SubClassOf>
    <SubClassOf><Class IRI="#NamedPizza"/><Class IRI="#Pizza"/></SubClassOf>
    <SubClassOf><Class IRI="#Margherita"/><Class IRI="#NamedPizza"/></SubClassOf>
    <SubClassOf>
        <Class IRI="#Margherita"/>
        <ObjectSomeValuesFrom><ObjectProperty IRI="#hasTopping"/><Class IRI="#MozzarellaTopping"/></ObjectSomeValuesFrom>
    </SubClassOf>
    <SubClassOf><Class IRI="#American"/><Class IRI="#NamedPizza"/></SubClassOf>
    <SubClassOf><Class IRI="#Topping"/><Class IRI="#Food"/></SubClassOf>
    <SubClassOf><Class IRI="#CheeseTopping"/><Class IRI="#Topping"/></SubClassOf>
    <SubClassOf><Class IRI="#MozzarellaTopping"/><Class IRI="#CheeseTopping"/></SubClassOf>
    <ClassAssertion><Class IRI="#Margherita"/><NamedIndividual IRI="#TonightsPizza"/></ClassAssertion>
    <ClassAssertion><Class IRI="#MozzarellaTopping"/><NamedIndividual IRI="#Mozz1"/></ClassAssertion>
    <ClassAssertion><Class IRI="#Country"/><NamedIndividual IRI="#France"/></ClassAssertion>
    <ClassAssertion><Class IRI="#City"/><NamedIndividual IRI="#Paris"/></ClassAssertion>
    <ObjectPropertyAssertion>
        <ObjectProperty IRI="#hasTopping"/><NamedIndividual IRI="#TonightsPizza"/><NamedIndividual IRI="#Mozz1"/>
    </ObjectPropertyAssertion>
    <ObjectPropertyAssertion>
        <ObjectProperty IRI="#hasCapital"/><NamedIndividual IRI="#France"/><NamedIndividual IRI="#Paris"/>
    </ObjectPropertyAssertion>
    <DataPropertyAssertion>
        <DataProperty IRI="#population"/><NamedIndividual IRI="#Paris"/>
        <Literal datatypeIRI="http://www.w3.org/2001/XMLSchema#integer">2100000</Literal>
    </DataPropertyAssertion>
    <AnnotationAssertion>
        <AnnotationProperty abbreviatedIRI="rdfs:label"/><IRI>#Margherita</IRI><Literal xml:lang="en">Margherita</Literal>
    </AnnotationAssertion>
    <AnnotationAssertion>
        <AnnotationProperty abbreviatedIRI="rdfs:comment"/><IRI>#Margherita</IRI>
        <Literal xml:lang="en">A pizza with only tomato and mozzarella</Literal>
    </AnnotationAssertion>
    <AnnotationAssertion>
        <AnnotationProperty abbreviatedIRI="rdfs:label"/><IRI>#France</IRI><Literal xml:lang="de">Frankreich</Literal>
    </AnnotationAssertion>
    <AnnotationAssertion>
        <AnnotationProperty abbreviatedIRI="rdfs:label"/><IRI>#France</IRI><Literal xml:lang="en">France</Literal>
    </AnnotationAssertion>
</Ontology>
"##;

fn food() -> Ontology {
    parse_ontology(TURTLE, "food.ttl").unwrap().0
}

fn engine_with(o: Ontology) -> SigmaEngine {
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    engine.install_starting_knowledge(&id).unwrap();
    engine.install_ontology(o, &id).unwrap();
    engine
}

#[test]
fn every_serialization_reads_the_same() {
    let (turtle, f) = parse_ontology(TURTLE, "a.ttl").unwrap();
    assert_eq!(f, Format::Turtle);
    assert_eq!(turtle.name, "Food and places");
    assert_eq!(turtle.iri.as_deref(), Some("http://example.org/food"));
    for (src, format) in [(RDF_XML, Format::RdfXml), (FUNCTIONAL, Format::Functional), (OWL_XML, Format::OwlXml)] {
        let (o, f) = parse_ontology(src, "b.owl").unwrap_or_else(|e| panic!("{format:?}: {e}"));
        assert_eq!(f, format);
        assert_eq!(o, turtle, "{format:?}");
    }
    let s = turtle.summary();
    assert_eq!((s.classes, s.individuals), (10, 4));
    let m = turtle.entities.iter().find(|e| e.word == "margherita").unwrap();
    assert_eq!(m.parents, ["named pizza"], "the restriction is not a superclass");
    assert_eq!(m.comment.as_deref(), Some("A pizza with only tomato and mozzarella"));
    let france = turtle.entities.iter().find(|e| e.word == "france").unwrap();
    assert!(france.individual);
    assert_eq!(france.label, "France", "the English label");
    assert_eq!(france.facts, [("has capital".to_string(), vec!["paris".to_string()])]);
    let pizza = turtle.entities.iter().find(|e| e.word == "tonights pizza").unwrap();
    assert_eq!(pizza.label, "Tonights Pizza", "named from its IRI, capitals kept");
    turtle.validate().unwrap();
}

#[test]
fn reads_n_triples_and_rejects_what_it_cannot() {
    let nt = "<http://x.org/A> <http://www.w3.org/2000/01/rdf-schema#subClassOf> <http://x.org/B> .\n\
              <http://x.org/a1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://x.org/A> .\n";
    let (o, f) = parse_ontology(nt, "x.nt").unwrap();
    assert_eq!(f, Format::Turtle);
    assert_eq!(o.name, "x");
    assert_eq!(o.entities.len(), 3);
    assert!(parse_ontology("Ontology: <http://x.org>\nClass: A\n", "m.omn").unwrap_err().contains("Manchester"));
    assert!(parse_ontology("@prefix : <http://x.org/> .\n:a :b \"unterminated .\n", "t.ttl").is_err());
    assert!(parse_ontology("<rdf:RDF><unclosed></rdf:RDF>", "x.owl").is_err());
    assert!(parse_ontology("@prefix : <http://x.org/> .\n", "empty.ttl").unwrap_err().contains("no named"));
    let big: String = (0..=MAX_ENTITIES)
        .map(|i| format!("<http://x.org/C{i}> a <http://www.w3.org/2002/07/owl#Class> .\n"))
        .collect();
    assert!(parse_ontology(&big, "big.nt").unwrap_err().contains("at most"));
}

#[test]
fn answers_questions_about_classes() {
    let e = engine_with(food());
    let ask = |q: &str| e.answer_text(q).unwrap_or_else(|| panic!("no answer to {q:?}"));
    let a = ask("What is a margherita?");
    assert!(a.starts_with("A margherita is a named pizza. So it is also a pizza and a food."), "{a}");
    assert!(a.contains("A pizza with only tomato and mozzarella."), "{a}");
    assert_eq!(ask("Is a margherita a pizza?"), "Yes: A margherita is a named pizza, which is a pizza.");
    assert_eq!(ask("is a margherita a named pizza?"), "Yes, a margherita is a named pizza.");
    assert_eq!(ask("is a margherita a topping?"), "No, a margherita is not a topping that I know of.");
    let a = ask("what kinds of named pizza do you know?");
    assert!(a.starts_with("Kinds of named pizza I know (3 counting their own kinds): american and margherita."), "{a}");
    let a = ask("What kinds of food do you know?");
    assert!(a.contains("pizza and topping") && a.contains("counting their own kinds"), "{a}");
    assert_eq!(ask("what kinds of margherita are there?"), "Examples of margherita I know: Tonights Pizza.");
    assert_eq!(e.owl_parents("Food and places", "mozzarella topping"), ["cheese topping"]);
}

#[test]
fn answers_questions_about_individuals_and_properties() {
    let e = engine_with(food());
    let ask = |q: &str| e.answer_text(q).unwrap_or_else(|| panic!("no answer to {q:?}"));
    assert_eq!(ask("What is the capital of France?"), "The capital of France is Paris.");
    assert_eq!(ask("what is France's capital?"), "The capital of France is Paris.");
    assert_eq!(ask("What is the population of Paris?"), "The population of Paris is 2100000.");
    assert_eq!(ask("Is France a country?"), "Yes, France is a country.");
    assert_eq!(ask("what has capital Paris?"), "France has capital Paris.");
    assert_eq!(ask("what toppings does tonights pizza have?"), "The topping of Tonights Pizza is Mozz1.");
    let a = ask("Tell me about France");
    assert!(a.starts_with("France is a country.") && a.contains("The capital of France is Paris."), "{a}");
    assert!(ask("is Tonights Pizza a food?").starts_with("Yes: Tonights Pizza is a margherita, which is a named pizza"));
    // The built-in knowledge still answers what the ontology does not know.
    assert!(ask("what is a fork?").contains("utensil"));
    assert_eq!(ask("what is 47 plus 38?"), "47 plus 38 is 85.");
}

#[test]
fn removing_an_ontology_forgets_it() {
    let mut e = engine_with(food());
    let atoms = e.variables().len();
    assert!(e.answer_text("what is a margherita?").is_some());
    assert!(e.remove_ontology("Food and places"));
    assert!(e.ontologies().is_empty());
    assert!(e.answer_owl("what is a margherita?").is_none());
    assert!(e.knowledge_bases().iter().all(|k| !k.name.starts_with("owl-")));
    assert!(!e.remove_ontology("Food and places"));
    // Installing it again (or a changed version) works.
    let id = NodeIdentity::generate();
    e.install_ontology(food(), &id).unwrap();
    e.install_ontology(food(), &id).unwrap();
    assert_eq!(e.ontologies().len(), 1);
    assert!(e.variables().len() >= atoms);
}

#[test]
fn large_ontologies_are_split_and_walked_across_parts() {
    // A tree of 700 classes: C0 at the root, each C(i) under C((i-1)/3), with a comment each.
    let mut src =
        String::from("@prefix : <http://x.org/t#> .\n@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n");
    src.push_str("@prefix owl: <http://www.w3.org/2002/07/owl#> .\n:C0 a owl:Class .\n");
    for i in 1..700 {
        src.push_str(&format!(":C{i} rdfs:subClassOf :C{} ; rdfs:comment \"Class number {i}\" .\n", (i - 1) / 3));
    }
    src.push_str(":leaf a :C699 .\n");
    let (o, _) = parse_ontology(&src, "tree.ttl").unwrap();
    let bases = o.knowledge().unwrap();
    assert!(bases.len() >= 3, "{} parts", bases.len());
    assert!(bases.iter().all(|b| b.nodes.len() <= CHUNK));
    let e = engine_with(o);
    let name = "tree";
    assert_eq!(e.owl_parents(name, "c699"), ["c232"]);
    let chain = e.owl_is_a(name, "leaf", "c0").unwrap();
    assert_eq!(chain, ["leaf", "c699", "c232", "c77", "c25", "c8", "c2", "c0"]);
    let (kinds, _) = e.owl_kinds(name, "c0");
    assert_eq!(kinds, ["c1", "c2", "c3"]);
    let below = e.owl_descendants(name, "c13");
    assert!(below.contains("c40") && below.contains("c364") && !below.contains("c14"), "{below:?}");
    assert!(e.answer_text("what is c699?").unwrap().contains("Class number 699"));
}

#[test]
fn imported_ontologies_are_stored_and_synced() {
    let dir = std::env::temp_dir().join(format!("sigma-owl-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = FactorStore::open(dir.join("a.redb")).unwrap();
    let b = FactorStore::open(dir.join("b.redb")).unwrap();
    a.save_ontology(&food()).unwrap();
    assert_eq!(a.load_ontologies().unwrap(), [food()]);
    let mut engine = SigmaEngine::new();
    assert!(a.install_ontologies(&mut engine).unwrap().is_empty());
    assert!(engine.answer_text("what is the capital of France?").is_some());
    // A paired device gets it with the rest of the state, and its running engine learns it.
    let mut other = SigmaEngine::new();
    let from = a.load_or_create_identity().unwrap().author_pubkey();
    let report = b.merge_sync_state(from, a.export_sync_state().unwrap()).unwrap();
    b.refresh_engine(&mut other, &report).unwrap();
    assert_eq!(other.answer_text("what is the capital of France?").as_deref(), Some("The capital of France is Paris."));
    // Forgetting it there forgets it here.
    assert!(b.delete_ontology("Food and places").unwrap());
    assert!(!b.delete_ontology("Food and places").unwrap());
    let report = a.merge_sync_state(from, b.export_sync_state().unwrap()).unwrap();
    a.refresh_engine(&mut engine, &report).unwrap();
    assert!(engine.ontologies().is_empty() && a.load_ontologies().unwrap().is_empty());
    // An invalid ontology is never stored.
    let mut bad = food();
    bad.entities[0].parents.push("nothing like it".into());
    assert!(a.save_ontology(&bad).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn undeclared_properties_link_individuals() {
    let src = "@prefix : <http://example.org/geo#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
               <http://example.org/geo> a owl:Ontology .\n:Country a owl:Class .\n:France a :Country ; :hasCapital :Paris .\n";
    let (o, _) = parse_ontology(src, "geo.ttl").unwrap();
    assert_eq!(o.name, "geo");
    assert_eq!((o.summary().classes, o.summary().individuals), (1, 2));
    let mut e = engine_with(o);
    assert_eq!(e.answer_text("What is the capital of France?").as_deref(), Some("The capital of France is Paris."));
    e.remove_ontology("geo");
    assert_eq!(e.answer_text("What is the capital of France?"), None);
}

/// The same ontology nested `depth` levels deep, in each serialization: class expressions in
/// functional syntax and OWL/XML, blank nodes and lists in Turtle, node and property elements
/// in RDF/XML.
fn nested(depth: usize) -> Vec<(Format, String)> {
    let x = "http://x.org/";
    let functional = format!(
        "Prefix(:=<{x}>)\nOntology(<{x}o>\nDeclaration(Class(:A))\nSubClassOf(:A {}:B{}))\n",
        "ObjectIntersectionOf(".repeat(depth.saturating_sub(2)),
        ")".repeat(depth.saturating_sub(2)),
    );
    let owl_xml = format!(
        "<Ontology xmlns=\"http://www.w3.org/2002/07/owl#\" ontologyIRI=\"{x}o\">\
         <Declaration><Class IRI=\"{x}A\"/></Declaration>{}{}</Ontology>",
        "<ObjectIntersectionOf>".repeat(depth - 1),
        "</ObjectIntersectionOf>".repeat(depth - 1),
    );
    let turtle_blanks = format!(
        "@prefix : <{x}> .\n:A a <http://www.w3.org/2002/07/owl#Class> ; :p {}:b{} .\n",
        "[ :p ".repeat(depth),
        " ]".repeat(depth)
    );
    let turtle_lists = format!(
        "@prefix : <{x}> .\n:A a <http://www.w3.org/2002/07/owl#Class> ; :p {}{} .\n",
        "( ".repeat(depth),
        ")".repeat(depth)
    );
    let rdf_xml = format!(
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:x=\"{x}\">\
         <rdf:Description rdf:about=\"{x}a\"><rdf:type rdf:resource=\"http://www.w3.org/2002/07/owl#Class\"/>{}{}\
         </rdf:Description></rdf:RDF>",
        "<x:p><rdf:Description>".repeat((depth - 2) / 2),
        "</rdf:Description></x:p>".repeat((depth - 2) / 2),
    );
    vec![
        (Format::Functional, functional),
        (Format::OwlXml, owl_xml),
        (Format::Turtle, turtle_blanks),
        (Format::Turtle, turtle_lists),
        (Format::RdfXml, rdf_xml),
    ]
}

#[test]
fn deeply_nested_files_are_refused_and_never_overflow_the_stack() {
    // A hostile or broken file nested a hundred thousand levels deep is refused with a reason
    // instead of overflowing the stack (which aborts the whole process). The work runs on a
    // small stack, so a parser that recursed without bound would crash here.
    let refused = std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(|| {
            nested(100_000)
                .into_iter()
                .map(|(format, src)| (format, detect_format(&src).unwrap(), parse_ontology(&src, "deep.owl")))
                .collect::<Vec<_>>()
        })
        .unwrap()
        .join()
        .expect("parsing a deeply nested file must not crash");
    for (format, detected, result) in refused {
        assert_eq!(detected, format);
        let e = result.expect_err("a file nested 100000 levels deep is refused");
        assert!(e.contains("nested more than"), "{format:?}: {e}");
    }
}

#[test]
fn files_nested_up_to_the_limit_are_read_on_a_small_stack() {
    // Everything up to the limit is read, with room to spare on a 1 MiB stack in an
    // unoptimized build; one level more is refused.
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(|| {
            for (format, src) in nested(MAX_NESTING) {
                let (o, f) = parse_ontology(&src, "deep.owl").unwrap_or_else(|e| panic!("{format:?}: {e}"));
                assert_eq!(f, format);
                o.validate().unwrap();
            }
            for (format, src) in nested(MAX_NESTING + 2) {
                assert!(parse_ontology(&src, "deep.owl").unwrap_err().contains("nested more than"), "{format:?}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A small ontology named `name`, in which country `n` has capital city `n`.
fn capitals(name: &str, n: usize) -> Ontology {
    let src = format!(
        "@prefix : <http://example.org/c{n}#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
         @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
         <http://example.org/c{n}> a owl:Ontology ; rdfs:label \"{name}\" .\n:Country a owl:Class .\n\
         :Land{n} a :Country ; rdfs:label \"Land{n}\" ; :hasCapital :Town{n} .\n:Town{n} rdfs:label \"Town{n}\" .\n"
    );
    let (o, _) = parse_ontology(&src, "c.ttl").unwrap();
    assert_eq!(o.name, name);
    o
}

#[test]
fn ontologies_whose_names_differ_only_in_case_or_punctuation_are_kept_apart() {
    // These names are all different, but read alike once case and punctuation are dropped.
    let names = ["Geo", "geo", "GEO", "ge-o", "ge o", "ge.o", "ge_o", "-", "_", "."];
    let ontologies: Vec<Ontology> = names.iter().enumerate().map(|(n, name)| capitals(name, n)).collect();
    let mut seen = HashSet::new();
    for o in &ontologies {
        for kb in o.knowledge().unwrap() {
            assert!(seen.insert(kb.name.clone()), "{} shares knowledge base {}", o.name, kb.name);
        }
    }
    let id = NodeIdentity::generate();
    let mut e = SigmaEngine::new();
    e.install_starting_knowledge(&id).unwrap();
    for o in &ontologies {
        e.install_ontology(o.clone(), &id).unwrap();
    }
    assert_eq!(e.ontologies().len(), names.len());
    let capital = |e: &SigmaEngine, n: usize| e.answer_text(&format!("what is the capital of land{n}?"));
    for (n, name) in names.iter().enumerate() {
        assert_eq!(capital(&e, n).as_deref(), Some(format!("The capital of Land{n} is Town{n}.").as_str()), "{name}");
    }
    // Should two names still give the same knowledge base names, the second is refused
    // rather than overwriting the first's knowledge.
    let clash = capitals("Clash", 20);
    let mut squatter = capitals("Other", 21).knowledge().unwrap().remove(0);
    squatter.name = clash.knowledge().unwrap()[0].name.clone();
    e.install_knowledge(squatter.clone(), &id).unwrap();
    assert!(e.install_ontology(clash, &id).unwrap_err().contains("clashes"));
    assert!(e.knowledge_bases().iter().any(|k| k.name == squatter.name && k.prefix == squatter.prefix));
    assert!(e.uninstall_knowledge(&squatter.name));
    // Forgetting one forgets nothing of the others.
    assert!(e.remove_ontology("geo"));
    assert_eq!(capital(&e, 1), None);
    for n in [0, 2, 3, 4, 5, 6, 7, 8, 9] {
        assert_eq!(
            capital(&e, n).as_deref(),
            Some(format!("The capital of Land{n} is Town{n}.").as_str()),
            "{}",
            names[n]
        );
    }
}

#[test]
fn whatever_is_parsed_passes_validation_and_installs() {
    // Long labels and names, labels that read alike, labels that are only punctuation, long
    // IRI values, long property names and an individual with more properties than are kept:
    // all of it is legal OWL, so it is imported, trimmed to the bounds `validate` checks.
    let long = "word ".repeat(80);
    let mut src = String::from(
        "@prefix : <http://example.org/odd#> .\n@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
         @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
         <http://example.org/odd> a owl:Ontology .\n:source a owl:AnnotationProperty .\n",
    );
    src.push_str(&format!(":LongLabel a owl:Class ; rdfs:label \"{long}\"@en .\n"));
    src.push_str(&format!(":{} a owl:Class .\n", "Very".repeat(60)));
    for i in 0..4 {
        // Four classes whose labels are the same 200 characters.
        src.push_str(&format!(
            ":Same{i} a owl:Class ; rdfs:subClassOf :LongLabel ; rdfs:label \"{}\" .\n",
            "a".repeat(200)
        ));
    }
    src.push_str(":Punct a owl:Class ; rdfs:label \"(),\" .\n");
    src.push_str(&format!(":hasThing rdfs:label \"{long}\" .\n:thing1 :hasThing :thing2 .\n"));
    src.push_str(&format!(":thing1 :source <http://example.org/odd#{}> .\n", "Long".repeat(100)));
    src.push_str(":many a owl:NamedIndividual");
    for i in 0..300 {
        src.push_str(&format!(" ; :prop{i} \"value {i}\""));
    }
    src.push_str(" .\n");
    let (o, _) = parse_ontology(&src, "odd.ttl").unwrap();
    o.validate().unwrap();
    assert_eq!(o.entities.iter().filter(|e| e.word.starts_with("aaaa")).count(), 4);
    let many = o.entities.iter().find(|e| e.word == "many").unwrap();
    assert!(many.facts.len() <= 256 && many.facts.len() > 200, "{}", many.facts.len());
    // Its knowledge compiles and installs.
    let e = engine_with(o.clone());
    assert_eq!(e.ontologies().len(), 1);
    assert_eq!(e.owl_parents("odd", &o.entities.iter().find(|e| e.word.starts_with("aaaa")).unwrap().word).len(), 1);
}
