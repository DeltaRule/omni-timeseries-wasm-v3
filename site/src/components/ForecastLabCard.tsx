// Manual forecast lab card (Analyse & Predict → Manual): explicit target /
// exogenous / derived-feature controls, the horizon actually used, the
// future-row requirement, and one overlay graph with every selected method
// plus its metrics and diagnostics. Kept out of App.tsx so the page stays
// readable and the card is unit-testable by SSR markup.
import { useRef, useState } from "react";

import { SeriesLineChart } from "@/components/Charts";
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
import type { ForecastLabResult } from "@/lib/forecast-lab";
import {
  FORECAST_MODEL_KEYS,
  FORECAST_MODEL_LABELS,
  type ForecastModelKey,
} from "@/lib/pipeline";

/** Human label for the lab status (never colour alone). */
export function forecastLabStageLabel(
  status: ForecastLabResult["stage"]["status"],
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

export interface ForecastLabCardProps {
  result: ForecastLabResult;
  /** Explicit manual exog override, or null while relevance selection is used. */
  selectedFeatureNames: string[] | null;
  onToggleFeature: (name: string) => void;
  onUseRelevantFeatures: () => void;
  onClearFeatures: () => void;
  /** Models fitted for the overlay (the single picker model is always included). */
  selectedModels: ForecastModelKey[];
  /** The single picker model: always fitted, so its toggle is disabled. */
  primaryModel: ForecastModelKey;
  onToggleModel: (model: ForecastModelKey) => void;
  /** Derived date features (calendar sines) are included in the candidate set. */
  includeCalendarSines: boolean;
  onToggleCalendarSines: () => void;
  futureRowsText: string;
  onFutureRowsTextChange: (text: string) => void;
  onApplyFutureRows: () => void;
  onClearFutureRows: () => void;
  futureRowsApplied: boolean;
  futureRowsError: string | null;
}

export function ForecastLabCard({
  result,
  selectedFeatureNames,
  onToggleFeature,
  onUseRelevantFeatures,
  onClearFeatures,
  selectedModels,
  primaryModel,
  onToggleModel,
  includeCalendarSines,
  onToggleCalendarSines,
  futureRowsText,
  onFutureRowsTextChange,
  onApplyFutureRows,
  onClearFutureRows,
  futureRowsApplied,
  futureRowsError,
}: ForecastLabCardProps) {
  const futureRowsFileRef = useRef<HTMLInputElement>(null);
  const [futureRowsFileError, setFutureRowsFileError] = useState<string | null>(
    null,
  );
  const { selection, future, models, best, overlay, exogNames, cleaning, stage } =
    result;
  const isSelected = (name: string): boolean =>
    selectedFeatureNames === null
      ? selection.selected.some((feature) => feature.name === name)
      : selectedFeatureNames.includes(name);
  // CSV column names may contain spaces or punctuation, which are not
  // valid in an HTML id: derive a stable, safe id for the label pairing.
  const featureId = (name: string): string =>
    `exog-${name.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
  const okModels = models.filter((entry) => entry.outcome.status === "ok");
  const failedModels = models.filter((entry) => entry.outcome.status === "error");
  const externalTemplate = selection.selected
    .filter((feature) => feature.kind === "column")
    .map((feature) => feature.name);
  const template =
    externalTemplate.length === 0 ? "" : `time,${externalTemplate.join(",")}`;
  const hasUnavailableMape = okModels.some(
    (entry) =>
      entry.outcome.status === "ok" &&
      entry.outcome.value.testMetrics?.mape === null,
  );
  return (
    <Card className="lg:col-span-2">
      <CardHeader className="pb-3">
        <CardTitle className="flex flex-wrap items-center gap-2">
          Manual forecast lab — target, exogenous &amp; derived features
          <Badge variant={stage.status === "ok" ? "secondary" : "outline"}>
            {forecastLabStageLabel(stage.status)}
          </Badge>
        </CardTitle>
        <CardDescription>
          Internal features are the AR/MA/seasonal terms each model fits on the
          target plus the calendar/date sines generated from the time axis.
          External features are the other CSV columns ranked against the target.
          Every selected external column needs future values for the horizon;
          missing ones block the exogenous models with the reason below instead
          of silently falling back to a univariate fit.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap gap-2">
          <Badge variant="secondary">target “{selection.targetName}”</Badge>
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
          <Badge variant="secondary">
            {formatInt(result.future.horizon)}-step horizon
          </Badge>
          <Badge variant="secondary">
            {exogNames.length} exogenous feature(s) in the models
          </Badge>
          <Badge variant="outline">
            {selection.ranked.length} candidate(s) ranked by {selection.method}
          </Badge>
        </div>
        {cleaning.notes.map((note) => (
          <Alert key={note}>
            <AlertDescription className="break-words">{note}</AlertDescription>
          </Alert>
        ))}

        <div className="space-y-2">
          <h3 className="text-sm font-semibold">
            Exogenous features (external CSV columns + date sines)
          </h3>
          {selection.ranked.length > 0 ? (
            <ul className="grid gap-1 sm:grid-cols-2">
              {selection.ranked.map((feature) => (
                <li key={feature.name} className="flex items-center gap-2">
                  <input
                    id={featureId(feature.name)}
                    type="checkbox"
                    className="h-4 w-4"
                    checked={isSelected(feature.name)}
                    onChange={() => onToggleFeature(feature.name)}
                  />
                  <Label
                    htmlFor={featureId(feature.name)}
                    className="flex flex-wrap items-center gap-1 text-xs font-normal"
                  >
                    {feature.name}
                    <span className="text-muted-foreground">
                      ({feature.kind === "calendar"
                        ? `date ${feature.period ?? "?"} sine`
                        : "CSV column"}
                      , score {formatNumber(feature.score, 3)})
                    </span>
                  </Label>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted-foreground">
              No candidate feature was ranked against the target.
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button type="button" size="sm" variant="outline" onClick={onUseRelevantFeatures}>
              Use relevance-selected features
            </Button>
            <Button type="button" size="sm" variant="outline" onClick={onClearFeatures}>
              Clear exogenous features
            </Button>
            <span className="text-xs text-muted-foreground">
              {selectedFeatureNames === null
                ? "Automatic: the relevance ranking decides (|score| threshold)."
                : `Manual override: ${selectedFeatureNames.length} feature(s) selected.`}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <input
              id="lab-calendar-sines"
              type="checkbox"
              className="h-4 w-4"
              checked={includeCalendarSines}
              onChange={onToggleCalendarSines}
            />
            <Label htmlFor="lab-calendar-sines" className="text-xs font-normal">
              Include calendar/date sines as derived internal features
            </Label>
          </div>
          <p className="text-xs text-muted-foreground">
            Internal AR/MA/seasonal lag terms are fitted by each model itself;
            this toggle controls the date sines generated from the time axis.
          </p>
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
        </div>

        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Methods on the graph</h3>
          <ul className="grid gap-1 sm:grid-cols-2">
            {FORECAST_MODEL_KEYS.map((model) => {
              const isPrimary = model === primaryModel;
              return (
                <li key={model} className="flex items-center gap-2">
                  <input
                    id={`overlay-${model}`}
                    type="checkbox"
                    className="h-4 w-4"
                    checked={selectedModels.includes(model)}
                    disabled={isPrimary}
                    onChange={() => onToggleModel(model)}
                  />
                  <Label
                    htmlFor={`overlay-${model}`}
                    className="text-xs font-normal"
                  >
                    {FORECAST_MODEL_LABELS[model]}
                    {isPrimary ? " (selected above)" : ""}
                  </Label>
                </li>
              );
            })}
          </ul>
          <p className="text-xs text-muted-foreground">
            The single forecast model picked above is always fitted; these
            checkboxes add/remove the other curves from the overlay (and act as
            the legend toggles).
          </p>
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
              Future values ready for {future.horizon} step(s){" "}
              {future.timestampsProvided
                ? "from the supplied rows"
                : "on extrapolated timestamps"}
              {future.calendar.length > 0
                ? `; date features generated for ${future.calendar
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
              <Label htmlFor="lab-future-rows">
                Future rows CSV (paste, append or upload; header example:{" "}
                <code>{template}</code>)
              </Label>
              <textarea
                id="lab-future-rows"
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
                            error instanceof Error ? error.message : String(error),
                          );
                        });
                    }
                  }}
                />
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
                  One row per future step, oldest first, timestamps on the
                  observed grid; date-derived features are generated from the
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
              {okModels.length} method(s) overlaid on one graph
              {best !== null && best.outcome.status === "ok"
                ? ` — best held-out RMSE: ${best.outcome.value.label}`
                : ""}
            </h3>
            <SeriesLineChart
              seriesList={overlay}
              ariaLabel="Observed held-out values and every selected forecast method (with interval bounds when available) overlaid on the same window"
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
                <TableHead className="text-right">sMAPE (%)</TableHead>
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
                        {metricText(outcome.value.testMetrics?.smape)}
                      </TableCell>
                      <TableCell className="text-right font-mono">
                        {metricText(outcome.value.trainMetrics?.rmse)}
                      </TableCell>
                    </>
                  ) : (
                    <TableCell colSpan={5} className="break-words text-xs">
                      {outcome.message}
                    </TableCell>
                  )}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
        {hasUnavailableMape ? (
          <p className="text-xs text-muted-foreground">
            MAPE is unavailable (“—”) for a model whose held-out slice contains
            a zero actual, because MAPE divides by the actual. MAE, RMSE and the
            zero-safe sMAPE column remain valid for comparing those rows.
          </p>
        ) : null}

        {failedModels.length > 0 ? (
          <Alert>
            <AlertTitle>
              {failedModels.length} method(s) did not run
            </AlertTitle>
            <AlertDescription>
              <ul className="list-disc space-y-1 pl-4">
                {failedModels.map(({ model, label, outcome, blockedReason }) => (
                  <li key={model} className="break-words">
                    <strong>
                      {blockedReason !== null ? `${label} (blocked)` : label}
                    </strong>
                    :{" "}
                    {outcome.status === "error" ? outcome.message : ""}
                  </li>
                ))}
              </ul>
            </AlertDescription>
          </Alert>
        ) : null}

        {result.diagnostics.length > 0 ? (
          <div className="space-y-1 text-xs text-muted-foreground">
            {result.diagnostics.map((entry) => (
              <p key={entry.model}>
                <strong>{entry.label}</strong>:{" "}
                {entry.notes.map((note) => note.message).join(" ")}
              </p>
            ))}
          </div>
        ) : null}

        <p className="text-xs text-muted-foreground">{stage.detail}</p>
      </CardContent>
    </Card>
  );
}

function metricText(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : formatNumber(value);
}
