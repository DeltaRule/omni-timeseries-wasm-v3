// Multivariate auto-pipeline card: selected external/date features,
// cleaning counts, the future-exogenous requirement (with a paste box and
// CSV upload for future rows) and the per-method overlay + metrics. Kept
// out of App.tsx so the page renders one self-contained section and the
// card is unit-testable by SSR markup like the other exported App
// components.
import { useRef, useState } from "react";

import { SeriesLineChart } from "@/components/Charts";
import { InfoTip } from "@/components/InfoTip";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatInt, formatNumber } from "@/lib/format";
import {
  MULTIVARIATE_MODEL_KEYS,
  type MultivariatePipelineResult,
  type MultivariateStageStatus,
} from "@/lib/multivariate";
import { forecastDiagnostics } from "@/lib/pipeline";

/** Human label for the multivariate stage status (never colour alone). */
export function multivariateStageLabel(
  status: MultivariateStageStatus,
): string {
  switch (status) {
    case "ok":
      return "Done";
    case "warning":
      return "Partial — needs attention, see below";
    case "blocked":
      return "Blocked — future exogenous values required";
    case "error":
      return "Needs attention — see below";
    default:
      return "Not started";
  }
}

/**
 * Header line a future-rows CSV must carry: a timestamp column plus every
 * selected external column that is still missing, named exactly as in the
 * uploaded CSV. Empty when nothing external is selected.
 */
export function futureRowsHeaderTemplate(
  result: MultivariatePipelineResult,
): string {
  const external = result.selection.selected
    .filter((feature) => feature.kind === "column")
    .map((feature) => feature.name);
  return external.length === 0 ? "" : `time,${external.join(",")}`;
}

export interface MultivariateAutoCardProps {
  result: MultivariatePipelineResult;
  /** Draft text being edited in the paste box. */
  futureRowsText: string;
  onFutureRowsTextChange: (text: string) => void;
  /**
   * Applies the draft to the pipeline. Kept explicit so typing never
   * re-runs every forecast model on each keystroke.
   */
  onApplyFutureRows: () => void;
  /** Clears both the draft and the applied future rows. */
  onClearFutureRows: () => void;
  /** Whether the draft is already the text the result was computed from. */
  futureRowsApplied: boolean;
  /** Parse error of the applied future rows (kept visible, never swallowed). */
  futureRowsError: string | null;
  /** Target series for flat-forecast diagnostics (optional). */
  values?: Float64Array;
}

export function MultivariateAutoCard({
  result,
  futureRowsText,
  onFutureRowsTextChange,
  onApplyFutureRows,
  onClearFutureRows,
  futureRowsApplied,
  futureRowsError,
  values,
}: MultivariateAutoCardProps) {
  const futureRowsFileRef = useRef<HTMLInputElement>(null);
  const [futureRowsFileError, setFutureRowsFileError] = useState<string | null>(
    null,
  );
  const {
    selection,
    future,
    models,
    best,
    overlay,
    cleaning,
    stage,
    exogNames,
  } = result;
  const template = futureRowsHeaderTemplate(result);
  const okModels = models.filter((entry) => entry.outcome.status === "ok");
  const failedModels = models.filter((entry) => entry.outcome.status === "error");
  return (
    <Card className="lg:col-span-2">
      <CardHeader className="pb-3">
        <CardTitle className="flex flex-wrap items-center gap-2">
          Multivariate auto pipeline — external + internal features
          <Badge variant={stage.status === "ok" ? "secondary" : "outline"}>
            {multivariateStageLabel(stage.status)}
          </Badge>
        </CardTitle>
        <CardDescription>
          Internal features are the AR/MA/seasonal terms each model fits on
          the target plus the calendar/date sines generated from the time axis;
          external features are the other CSV columns. Relevance is decided by{" "}
          <code>multi_series_feature_selection_series</code> (|score| ≥{" "}
          {selection.minAbsScore}, at most {selection.maxFeatures}), and a
          manual override list remains supported by the library. Future values
          are required for every selected external column: missing ones block
          the exogenous models with the reason below instead of being silently
          ignored.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap gap-2">
          <Badge variant="secondary">
            target “{selection.targetName}”
          </Badge>
          <Badge variant="secondary">
            {formatInt(cleaning.rawRows)} rows → {formatInt(cleaning.cleanedSamples)} cleaned samples
          </Badge>
          <Badge variant="secondary">
            {cleaning.missingCount} missing value(s) filled
            {cleaning.missingFilledBy ? ` by ${cleaning.missingFilledBy}` : ""}
          </Badge>
          <Badge variant="secondary">
            {cleaning.duplicatesCollapsed} duplicate timestamp(s) collapsed
          </Badge>
          <Badge variant="outline">
            {exogNames.length} feature(s) in the exogenous models
          </Badge>
        </div>
        {cleaning.notes.map((note) => (
          <Alert key={note}>
            <AlertDescription className="break-words">{note}</AlertDescription>
          </Alert>
        ))}

        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Relevant features (auto-selected)</h3>
          {selection.ranked.length > 0 ? (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Rank</TableHead>
                  <TableHead>Feature</TableHead>
                  <TableHead>Kind</TableHead>
                  <TableHead className="text-right">Score</TableHead>
                  <TableHead>Used</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {selection.ranked.slice(0, 8).map((row) => (
                  <TableRow key={row.name}>
                    <TableCell>{row.rank}</TableCell>
                    <TableCell>{row.name}</TableCell>
                    <TableCell>
                      {row.kind === "calendar"
                        ? `date (${row.period ?? "?"} sine)`
                        : "CSV column"}
                    </TableCell>
                    <TableCell className="text-right font-mono">
                      {formatNumber(row.score, 3)}
                    </TableCell>
                    <TableCell>
                      {selection.selected.some((entry) => entry.name === row.name)
                        ? "yes"
                        : "no"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : (
            <p className="text-sm text-muted-foreground">
              No candidate feature was ranked.
            </p>
          )}
          {selection.note ? (
            <p className="text-xs text-muted-foreground">{selection.note}</p>
          ) : null}
          {selection.excluded.length > 0 ? (
            <p className="text-xs text-muted-foreground">
              Excluded before ranking:{" "}
              {selection.excluded
                .map((entry) => `${entry.name} — ${entry.reason}`)
                .join("; ")}
            </p>
          ) : null}
          {selection.redundant.length > 0 ? (
            <p className="text-xs text-muted-foreground">
              Dropped as near-duplicates:{" "}
              {selection.redundant
                .map(
                  (entry) =>
                    `${entry.name} duplicates ${entry.withName} (r = ${formatNumber(entry.correlation, 3)})`,
                )
                .join("; ")}
              .
            </p>
          ) : null}
          {selection.selected.length > 0 ? (
            <p className="text-xs text-muted-foreground">
              Selected:{" "}
              {selection.selected
                .map((entry) => `${entry.name} (${formatNumber(entry.score, 3)})`)
                .join(", ")}
              .
            </p>
          ) : null}
        </div>

        <div className="space-y-3">
          {!future.ready ? (
            <Alert>
              <AlertTitle>Future exogenous values required</AlertTitle>
              <AlertDescription className="break-words">
                {future.reason}
              </AlertDescription>
            </Alert>
          ) : (
            <p className="text-sm text-muted-foreground">
              Future exogenous values ready: {future.horizon} step(s){" "}
              {future.timestampsProvided
                ? "from the supplied rows"
                : "on extrapolated timestamps"}
              {future.calendar.length > 0
                ? `, date features generated for ${future.calendar
                    .map((entry) => entry.period)
                    .join(", ")}`
                : ""}
              .
            </p>
          )}
          {future.note ? (
            <p className="text-xs text-muted-foreground">{future.note}</p>
          ) : null}
          {template !== "" || futureRowsText !== "" || futureRowsApplied ? (
            <div className="space-y-2">
              <div className="flex items-center gap-1.5">
                <Label htmlFor="future-rows">
                  Future rows CSV (paste, append or upload rows; header example:{" "}
                  <code>{template}</code>)
                </Label>
                <InfoTip controlId="future-rows" />
              </div>
              <textarea
                id="future-rows"
                className="min-h-24 w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-xs shadow-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                placeholder={`${template}\n2024-02-01T00:00,<real value>,<real value>`}
                value={futureRowsText}
                onChange={(event) => onFutureRowsTextChange(event.target.value)}
                spellCheck={false}
              />
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  size="sm"
                  onClick={onApplyFutureRows}
                  disabled={futureRowsApplied}
                >
                  Use future rows
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setFutureRowsFileError(null);
                    onClearFutureRows();
                  }}
                >
                  Clear future rows
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => futureRowsFileRef.current?.click()}
                >
                  Upload future rows CSV
                </Button>
                <Input
                  ref={futureRowsFileRef}
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  aria-label="Upload future rows CSV"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (file) {
                      void file
                        .text()
                        .then((text) => {
                          setFutureRowsFileError(null);
                          onFutureRowsTextChange(text);
                        })
                        .catch((error: unknown) => {
                          setFutureRowsFileError(
                            error instanceof Error
                              ? error.message
                              : String(error),
                          );
                        });
                    }
                  }}
                />
                <span className="text-xs text-muted-foreground">
                  {futureRowsApplied
                    ? "The pipeline is using this text; edit it and apply again, or clear it."
                    : "Rows are applied on click, so typing does not re-run every model."}
                </span>
              </div>
              {futureRowsFileError ? (
                <p className="text-xs text-destructive break-words">
                  Future rows file could not be read: {futureRowsFileError}
                </p>
              ) : null}
              {futureRowsError ? (
                <p className="text-xs text-destructive break-words">
                  Future rows could not be parsed: {futureRowsError}
                </p>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Values must be real future values for the horizon ({future.horizon}{" "}
                  step(s)); date-derived features are generated from the future
                  timestamps automatically.
                </p>
              )}
            </div>
          ) : null}
          {future.rowProblems.length > 0 ? (
            <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
              {future.rowProblems.map((problem) => (
                <li key={problem} className="break-words">
                  {problem}
                </li>
              ))}
            </ul>
          ) : null}
        </div>

        {okModels.length > 0 ? (
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">
              {okModels.length} exogenous method(s) on one graph
              {best !== null && best.outcome.status === "ok"
                ? ` — best held-out RMSE: ${best.outcome.value.label}`
                : ""}
            </h3>
            <SeriesLineChart
              seriesList={overlay}
              ariaLabel="Observed held-out values and every exogenous forecast method overlaid on the same window"
            />
          </div>
        ) : null}

        {models.length > 0 ? (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Method</TableHead>
                <TableHead className="text-right">Held-out MAE</TableHead>
                <TableHead className="text-right">Held-out RMSE</TableHead>
                <TableHead className="text-right">Held-out MAPE (%)</TableHead>
                <TableHead className="text-right">Training RMSE</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {models.map(({ model, label, outcome }) => (
                <TableRow key={model}>
                  <TableCell>
                    {outcome.status === "ok" ? outcome.value.label : `${label} — failed`}
                    {best !== null && best.model === model ? " ★ best" : ""}
                  </TableCell>
                  {outcome.status === "ok" ? (
                    <>
                      <TableCell className="text-right font-mono">
                        {metricText(outcome.value.testMetrics?.mae)}
                      </TableCell>
                      <TableCell className="text-right font-mono">
                        {metricText(outcome.value.testMetrics?.rmse)}
                      </TableCell>
                      <TableCell className="text-right font-mono">
                        {metricText(outcome.value.testMetrics?.mape)}
                      </TableCell>
                      <TableCell className="text-right font-mono">
                        {metricText(outcome.value.trainMetrics?.rmse)}
                      </TableCell>
                    </>
                  ) : (
                    <TableCell colSpan={4} className="break-words text-xs">
                      {outcome.message}
                    </TableCell>
                  )}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}

        {failedModels.length > 0 ? (
          <Alert>
            <AlertTitle>
              {failedModels.length} exogenous method(s) failed
            </AlertTitle>
            <AlertDescription>
              <ul className="list-disc space-y-1 pl-4">
                {failedModels.map(({ model, label, outcome }) => (
                  <li key={model} className="break-words">
                    <strong>{label}</strong>:{" "}
                    {outcome.status === "error" ? outcome.message : ""}
                  </li>
                ))}
              </ul>
            </AlertDescription>
          </Alert>
        ) : null}

        {okModels.length > 0 ? (
          <div className="space-y-1 text-xs text-muted-foreground">
            {okModels.map(({ model, outcome }) => {
              if (outcome.status !== "ok") {
                return null;
              }
              const notes = forecastDiagnostics(
                outcome.value,
                values === undefined ? {} : { values },
              );
              if (notes.length === 0) {
                return null;
              }
              return (
                <p key={model}>
                  <strong>{outcome.value.label}</strong>:{" "}
                  {notes.map((note) => note.message).join(" ")}
                </p>
              );
            })}
          </div>
        ) : null}

        <p className="text-xs text-muted-foreground">{stage.detail}</p>
        <p className="text-xs text-muted-foreground">
          Requested methods: {MULTIVARIATE_MODEL_KEYS.join(", ")}. The existing
          univariate models and exports above are unchanged; this section adds
          the exogenous path alongside them.
        </p>
      </CardContent>
    </Card>
  );
}

function metricText(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : formatNumber(value);
}
