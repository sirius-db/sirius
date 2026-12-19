// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import org.apache.paimon.CoreOptions;
import org.apache.paimon.catalog.CatalogContext;
import org.apache.paimon.catalog.CatalogFactory;
import org.apache.paimon.catalog.Identifier;
import org.apache.paimon.data.GenericRow;
import org.apache.paimon.disk.IOManager;
import org.apache.paimon.schema.Schema;
import org.apache.paimon.table.source.DataSplit;
import org.apache.paimon.types.DataTypes;
import org.apache.paimon.types.RowKind;

/** Write two independent primary-key fixtures using Paimon 1.3.1. */
public class GenerateDeletionVectors {
    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Expected a new output directory");
        Path root = Files.createDirectory(Path.of(args[0])).toRealPath();
        generate(root.resolve("history"), false);
        generate(root.resolve("groups"), true);
    }

    private static void generate(Path output, boolean groups) throws Exception {
        var context = CatalogContext.create(new org.apache.paimon.fs.Path(output.toString()));
        try (var catalog = CatalogFactory.createCatalog(context);
             var io = IOManager.create(System.getProperty("java.io.tmpdir"))) {
            catalog.createDatabase("tpch", false);
            var id = Identifier.create("tpch", "dv");
            catalog.createTable(id, Schema.newBuilder()
                    .column("o_orderkey", DataTypes.BIGINT())
                    .column("o_custkey", DataTypes.BIGINT())
                    .primaryKey("o_orderkey")
                    .option("bucket", groups ? "1" : "16")
                    .option("merge-engine", "deduplicate")
                    .option("file.format", "parquet")
                    .option("manifest.format", "avro")
                    .option("deletion-vectors.enabled", "true").build(), false);
            var table = catalog.getTable(id);
            var options = new HashMap<String, String>();
            options.put(CoreOptions.COMPACTION_SIZE_RATIO.key(), "0");
            if (groups) options.put("parquet.block.size", "16384");
            for (int step = 1; step <= (groups ? 2 : 3); step++) {
                options.put("file.compression", step == 2 ? "uncompressed" : "zstd");
                var builder = table.copy(options).newBatchWriteBuilder();
                try (var writer = builder.newWrite(); var commit = builder.newCommit()) {
                    writer.withIOManager(io);
                    if (groups && step == 1) {
                        for (long k = 1; k <= 12000; k++) writer.write(GenericRow.of(k, 70000 + k));
                    } else if (groups) {
                        for (long k : new long[]{2, 2100, 2300, 4401, 7800, 11000}) {
                            writer.write(GenericRow.of(k, 90000 + k));
                        }
                    } else if (step == 1) {
                        writer.write(GenericRow.of(2L, 78002L));
                        writer.write(GenericRow.of(6789L, 102727L));
                        writer.write(GenericRow.of(186789L, 134707L));
                        writer.write(GenericRow.of(3552389L, 93106L));
                    } else if (step == 2) {
                        writer.write(GenericRow.ofKind(RowKind.DELETE, 2L, 78002L));
                        writer.write(GenericRow.of(186789L, 134708L));
                        writer.write(GenericRow.of(3552389L, 93107L));
                        writer.write(GenericRow.of(6789L, 102728L));
                    } else {
                        writer.write(GenericRow.of(2L, 78007L));
                    }
                    commit.commit(writer.prepareCommit());
                }
                long snapshot = table.latestSnapshot().orElseThrow().id();
                int files = 0;
                long[] rows = groups ? new long[]{12000, 6} : new long[]{4, 3, 1};
                for (var planned : table.newReadBuilder().newScan().plan().splits()) {
                    var split = (DataSplit) planned;
                    for (int i = 0; i < split.dataFiles().size(); i++) {
                        var file = split.dataFiles().get(i);
                        var dv = split.deletionFiles().isPresent()
                                ? split.deletionFiles().get().get(i) : null;
                        long deleted = step > 1 && files == 0 ? (groups ? 6 : 4) : 0;
                        if (!split.rawConvertible() || split.bucket() != 0 || files >= step
                                || file.rowCount() != rows[files] || file.level() != 5 - files
                                || (dv == null ? 0 : dv.cardinality()) != deleted) {
                            throw new IllegalStateException("Unexpected physical layout at " + snapshot);
                        }
                        System.out.printf("%s snapshot=%d file=%s rows=%d deleted=%d%n",
                                output.getFileName(), snapshot, file.fileName(), rows[files++], deleted);
                    }
                }
                if (files != step || snapshot != 2 * step) {
                    throw new IllegalStateException("Unexpected snapshot or file count");
                }
            }
        }
    }
}
