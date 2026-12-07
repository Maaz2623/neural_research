# M02 report-generation failure record

The first M02-MLP-XOR-V1 execution produced a raw result record, but report creation raised `UnicodeEncodeError` when writing a subscript character using Windows' default cp1252 encoding. The failure occurred after training and raw JSON serialization, not during the experiment. The raw record is preserved. Report generation was changed to explicit UTF-8, and a second complete run was recorded with its own report and raw data.
