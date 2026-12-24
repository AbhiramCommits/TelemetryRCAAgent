CREATE KEYSPACE IF NOT EXISTS telemetry
WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

CREATE TABLE IF NOT EXISTS telemetry.windows_by_entity (
    entity text,
    day int,
    ts_start bigint,
    features map<text, double>,
    PRIMARY KEY ((entity, day), ts_start)
);

CREATE TABLE IF NOT EXISTS telemetry.logs_by_entity (
    entity text,
    day int,
    ts_start bigint,
    template_id int,
    level text,
    message text,
    count int,
    PRIMARY KEY ((entity, day), ts_start, template_id)
);

CREATE TABLE IF NOT EXISTS telemetry.incidents (
    id text PRIMARY KEY,
    ts bigint,
    report text
);
