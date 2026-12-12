"""Shared standard-library types for the typed loads workloads."""

import json
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, NamedTuple, get_origin


@dataclass(slots=True)
class Job:
    url: str
    color: str
    name: str


@dataclass
class View:
    url: str
    name: str


@dataclass
class Jenkins:
    unlabeledLoad: dict[str, int]
    jobs: list[Job]
    description: str
    views: list[View]
    quietingDown: bool
    assignedLabels: list[dict[str, str]]
    nodeDescription: str
    useCrumbs: bool
    numExecutors: int
    mode: str
    slaveAgentPort: int
    overallLoad: dict[str, int]
    useSecurity: bool
    primaryView: View
    nodeName: str


@dataclass
class Polygon:
    type: str
    coordinates: list[list[tuple[float, float]]]


@dataclass
class Region:
    type: str
    properties: dict[str, str]
    geometry: Polygon


@dataclass
class Map:
    type: str
    features: list[Region]


@dataclass
class Event:
    description: str | None
    id: int
    logo: str | None
    name: str
    subTopicIds: list[int]
    subjectCode: str | None
    subtitle: str | None
    topicIds: list[int]


@dataclass
class Area:
    areaId: int
    blockIds: list[int]


@dataclass
class SeatCategory:
    areas: list[Area]
    seatCategoryId: int


@dataclass
class Price:
    amount: int
    audienceSubCategoryId: int
    seatCategoryId: int


@dataclass
class Performance:
    eventId: int
    id: int
    logo: str | None
    name: str | None
    prices: list[Price]
    seatCategories: list[SeatCategory]
    seatMapImage: str | None
    start: int
    venueCode: str


@dataclass
class Catalog:
    areaNames: dict[str, str]
    audienceSubCategoryNames: dict[str, str]
    blockNames: dict[str, str]
    events: dict[str, Event]
    performances: list[Performance]
    seatCategoryNames: dict[str, str]
    subTopicNames: dict[str, str]
    subjectNames: dict[str, str]
    topicNames: dict[str, str]
    topicSubTopics: dict[str, list[int]]
    venueNames: dict[str, str]


@dataclass
class Actor:
    login: str
    id: int


@dataclass
class Repository:
    id: int
    name: str


@dataclass
class GitHubEvent:
    created_at: str
    actor: Actor
    repo: Repository
    id: str
    type: str
    public: bool


@dataclass
class Envelope:
    sustain_start: int
    loop_end: int
    release_node: int
    sustain_end: int
    loop_start: int
    nodes: list[dict[str, int]]


@dataclass
class Instrument:
    pitch_pan_separation: int
    duplicate_note_action: int
    default_filter_cutoff_enabled: bool
    pitch_to_tempo_lock: int
    random_resonance_weight: int
    sample_map: None
    graph_insert: int
    midi_program: int
    midi_channel: int
    tuning: None
    default_filter_cutoff: int
    random_pan_weight: int
    volume_ramp_down: int
    default_filter_resonance: int
    duplicate_check_type: int
    pitch_envelope: Envelope
    midi_bank: int
    legacy_filename: str
    new_note_action: int
    midi_drum_set: int
    random_volume_weight: int
    volume_ramp_up: int
    default_filter_resonance_enabled: bool
    note_map: None
    volume_envelope: Envelope
    name: str
    pitch_pan_center: int
    fadeout: int
    panning_envelope: Envelope
    global_volume: int
    default_pan: int
    default_filter_mode: int
    random_cutoff_weight: int


@dataclass
class Pattern:
    rows: int
    data: list[dict[str, int]] | None
    name: str
    rows_per_measure: int
    rows_per_beat: int


@dataclass
class Sample:
    sustain_start: int
    vibrato_depth: int
    name: str
    loop_start: int
    legacy_filename: str
    vibrato_type: int
    vibrato_sweep: int
    sustain_end: int
    volume: int
    loop_end: int
    length: int
    global_volume: int
    c5_samplerate: int
    vibrato_rate: int
    pan: int


@dataclass
class Module:
    name: str
    orderlist: None
    pluginstate: None
    instruments: list[Instrument]
    patterns: list[Pattern]
    version: int
    samples: list[Sample]
    graphstate: None
    message: str | None


@dataclass
class Mesh:
    batches: list[dict[str, list[int]]]
    morphTargets: dict[str, list[float]]
    positions: list[float]
    tex0: list[float]
    colors: list[int]
    influences: list[tuple[float, int]]
    normals: list[float]
    indices: list[int]


@dataclass
class Poem:
    author: str
    paragraphs: list[str]
    rhythmic: str
    tags: list[str] | None = None


@dataclass
class Author:
    screen_name: str
    followers_count: int


# The single tweet fixture has a string ID, the search responses use integers.
@dataclass
class SingleTweet:
    id: str
    text: str
    user: Author
    retweet_count: int


@dataclass
class Tweet:
    id: int
    text: str
    user: Author
    in_reply_to_status_id: int | None


@dataclass
class Search:
    statuses: list[Tweet]


@dataclass
class Metadata:
    generated: int
    url: str
    title: str
    status: int
    api: str
    count: int


@dataclass
class Earthquake:
    mag: float
    place: str
    time: int
    updated: int
    tz: int | None
    url: str
    detail: str
    felt: int | None
    cdi: float | None
    mmi: float | None
    alert: str | None
    status: str
    tsunami: int
    sig: int
    net: str
    code: str
    ids: str
    sources: str
    types: str
    nst: int | None
    dmin: float | None
    rms: float
    gap: float | None
    magType: str
    type: str
    title: str


@dataclass
class Point:
    type: str
    coordinates: tuple[float, float, float]


@dataclass
class Feature:
    type: str
    properties: Earthquake
    geometry: Point
    id: str


@dataclass
class Earthquakes:
    type: str
    metadata: Metadata
    features: list[Feature]
    bbox: list[float]


@dataclass
class User:
    name: str
    groups: list[str]
    email: str | None = None


class Model(NamedTuple):
    annotation: object
    name: str
    coverage: str = "full"

    @classmethod
    def custom(cls, annotation):
        if annotation is Any:
            raise ValueError("Any would measure untyped loads")
        if get_origin(annotation):
            name = str(annotation)
        elif isinstance(annotation, type):
            name = annotation.__qualname__
        else:
            raise ValueError(f"Expected a type or type alias, got {annotation!r}")
        return cls(annotation, name, "custom")


def covers_input(raw, value) -> bool:
    """Does a typed result retain all supplied fields, including nested ones?"""
    if isinstance(raw, dict):
        if is_dataclass(value):
            value = {f.name: getattr(value, f.name) for f in fields(value)}
        return isinstance(value, dict) and all(
            k in value and covers_input(v, value[k]) for k, v in raw.items()
        )
    if isinstance(raw, list):
        return len(raw) == len(value) and all(
            covers_input(v, item) for v, item in zip(raw, value, strict=True)
        )
    return True


def same_typed_value(actual, expected) -> bool:
    """Check types all the way down, including bool vs int and list vs tuple."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            same_typed_value(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_typed_value(actual[k], v) for k, v in expected.items()
        )
    if is_dataclass(expected):
        return all(
            same_typed_value(getattr(actual, f.name), getattr(expected, f.name))
            for f in fields(expected)
        )
    return actual == expected


MODELS = {
    "apache.json": Model(Jenkins, "Jenkins"),
    "canada.json": Model(Map, "Map"),
    "ctm.json": Model(Catalog, "Catalog"),
    "github.json": Model(list[GitHubEvent], "list[GitHubEvent]", "partial"),
    "instruments.json": Model(Module, "Module"),
    "mesh.json": Model(Mesh, "Mesh"),
    "songci.json": Model(list[Poem], "list[Poem]"),
    "tweet.json": Model(SingleTweet, "SingleTweet", "partial"),
    "twitter.json": Model(Search, "Search", "partial"),
    "twitterescaped.json": Model(Search, "Search", "partial"),
    "usgs.json": Model(Earthquakes, "Earthquakes"),
}


def synthetic_inputs():
    """Extra typed-only documents, generated once outside the timing loop."""
    yield "user.json", b'{"name":"alice","groups":["admin"]}', Model(User, "User")
    users = []
    for i in range(1000):
        user = {"name": f"user{i}", "groups": ["admin", "staff"]}
        if i % 3:
            user["email"] = None if i % 3 == 1 else f"{i}@example.org"
        users.append(user)
    yield (
        "users.json",
        json.dumps(users, separators=(",", ":")).encode(),
        Model(list[User], "list[User]"),
    )
    points = {f"p{i}": [i, i / 8] for i in range(1000)}
    yield (
        "points.json",
        json.dumps(points, separators=(",", ":")).encode(),
        Model(dict[str, tuple[int, float]], "dict[str, tuple[int, float]]"),
    )
