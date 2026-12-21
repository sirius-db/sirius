// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Map;
import org.apache.paimon.CoreOptions;
import org.apache.paimon.catalog.Catalog;
import org.apache.paimon.catalog.CatalogContext;
import org.apache.paimon.catalog.CatalogFactory;
import org.apache.paimon.catalog.Identifier;
import org.apache.paimon.data.GenericRow;
import org.apache.paimon.deletionvectors.DeletionVector;
import org.apache.paimon.disk.IOManager;
import org.apache.paimon.schema.Schema;
import org.apache.paimon.shade.jackson2.com.fasterxml.jackson.databind.ObjectMapper;
import org.apache.paimon.table.Table;
import org.apache.paimon.table.source.DataSplit;
import org.apache.paimon.types.DataTypes;

/** Small two-commit visibility histories. Keep the expected results independent of the writer. */
public class GeneratePartitioned {
    private static final long[][][] WRITES = {
        {{7, 101, 10}, {8, 108, 10}, {7, 201, 20}, {9, 209, 20}},
        {{7, 102, 10}, {11, 111, 10}, {7, 202, 20}, {12, 212, 20}}
    };

    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Expected a new warehouse");
        Path root = Files.createDirectory(Path.of(args[0])).toRealPath();
        var context = CatalogContext.create(new org.apache.paimon.fs.Path(root.toString()));
        try (var catalog = CatalogFactory.createCatalog(context);
             var io = IOManager.create(System.getProperty("java.io.tmpdir"))) {
            catalog.createDatabase("tpch", false);
            for (String name : new String[]{"append", "append_multi", "mor", "dv", "first", "single_first"}) {
                write(catalog, io, name);
                capture(catalog.getTable(Identifier.create("tpch", name)), root, name);
            }
        }
    }

    private static void write(Catalog catalog, IOManager io, String name) throws Exception {
        boolean flat = name.equals("single_first");
        boolean multi = name.equals("append_multi");
        var id = Identifier.create("tpch", name);
        var schema = Schema.newBuilder().column("k", DataTypes.BIGINT())
                .column("v", DataTypes.BIGINT())
                .option("file.format", "parquet").option("manifest.format", "avro")
                .option("bucket", "1").option("bucket-key", "k");
        if (!flat) schema.column("p", DataTypes.BIGINT());
        if (multi) schema.column("q", DataTypes.BIGINT()).partitionKeys("q", "p");
        else if (!flat) schema.partitionKeys("p");
        if (!name.startsWith("append")) {
            schema.primaryKey(flat ? new String[]{"k"} : new String[]{"p", "k"})
                    .option("merge-engine", name.endsWith("first") ? "first-row" : "deduplicate");
            if (name.equals("dv")) schema.option("deletion-vectors.enabled", "true");
            if (name.equals("mor")) schema.option("write-only", "true");
        }
        catalog.createTable(id, schema.build(), false);
        var table = catalog.getTable(id);
        // Keep the older files instead of compacting both small writes together.
        // The DV fixture must leave masked rows on disk.
        for (int step = 0; step < WRITES.length; ++step) {
            var options = Map.of(CoreOptions.COMPACTION_SIZE_RATIO.key(), "0",
                    "file.compression", step == 0 ? "zstd" : "uncompressed");
            var builder = table.copy(options).newBatchWriteBuilder();
            try (var writer = builder.newWrite(); var commit = builder.newCommit()) {
                writer.withIOManager(io);
                for (long[] row : WRITES[step]) {
                    if (flat) {
                        if (row[2] == 10) writer.write(GenericRow.of(row[0], row[1]));
                    } else if (multi) {
                        writer.write(GenericRow.of(row[0], row[1], row[2] == 10 ? null : 0L, row[2]));
                    } else {
                        writer.write(GenericRow.of(row[0], row[1], row[2]));
                    }
                }
                commit.commit(writer.prepareCommit());
            }
        }
    }

    // Read history only after the second commit. A latest-snapshot substitution
    // must disagree with the explicit first-commit answer.
    private static void capture(Table table, Path root, String name) throws Exception {
        int columns = table.rowType().getFieldCount();
        var history = new ArrayList<>();
        long last = table.latestSnapshot().orElseThrow().id();
        for (long id = 1; id <= last; ++id) {
            var read = table.copy(Map.of("scan.snapshot-id", Long.toString(id))).newReadBuilder();
            var plan = read.newScan().plan();
            var files = new ArrayList<>();
            for (var part : plan.splits()) {
                var split = (DataSplit) part;
                if (split.snapshotId() != id || split.bucket() != 0) {
                    throw new IllegalStateException("Unexpected snapshot or bucket");
                }
                for (int i = 0; i < split.dataFiles().size(); ++i) {
                    var file = split.dataFiles().get(i);
                    var dv = split.deletionFiles().isPresent() ? split.deletionFiles().get().get(i) : null;
                    if (dv != null) {
                        var mask = DeletionVector.read(table.fileIO(), dv);
                        if (mask.getCardinality() != 1 || !mask.isDeleted(0)) {
                            throw new IllegalStateException("Expected the first physical row masked");
                        }
                    }
                    Path path = Path.of(split.bucketPath()).resolve(file.fileName());
                    files.add(Map.of("path", root.relativize(path).toString(),
                            "rows", file.rowCount(), "level", file.level(),
                            "deleted", dv == null ? 0L : 1L,
                            "raw", split.rawConvertible()));
                }
            }
            var rows = new ArrayList<Long[]>();
            try (var reader = read.newRead().createReader(plan);
                 var it = reader.toCloseableIterator()) {
                while (it.hasNext()) {
                    var r = it.next();
                    var row = new Long[columns];
                    for (int i = 0; i < columns; ++i) {
                        if (!r.isNullAt(i)) row[i] = r.getLong(i);
                    }
                    rows.add(row);
                }
            }
            history.add(Map.of("snapshot", id, "files", files, "rows", rows));
        }
        new ObjectMapper().writeValue(root.resolve(name + ".json").toFile(), history);
    }
}
